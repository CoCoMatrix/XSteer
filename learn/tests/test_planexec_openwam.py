"""Offline checks of the OpenWAM S1 adapter (methods/planexec/openwam_s1), no GPU or weights.

Needs the openwam environment (OpenWAM installed); skipped elsewhere.
"""

import numpy as np
import pytest

pytest.importorskip("openwam")
torch = pytest.importorskip("torch")

from xsteer_learn.methods.planexec.openwam_s1 import common, platforms  # noqa: E402
from xsteer_learn.methods.planexec.openwam_s1.model_patch import (  # noqa: E402
    expand_valid,
    prefix_mask,
    prefix_rope,
)


def random_wxyz(rng, n):
    q = rng.normal(size=(n, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q * np.sign(q[:, :1])  # w >= 0


def test_pose_round_trip_through_eef20():
    rng = np.random.default_rng(0)
    left = np.concatenate([rng.normal(size=(5, 3)), random_wxyz(rng, 5)], 1)
    right = np.concatenate([rng.normal(size=(5, 3)), random_wxyz(rng, 5)], 1)
    grip_l, grip_r = rng.uniform(size=5), rng.uniform(size=5)
    x = common.eef20(left, grip_l, right, grip_r)
    assert x.shape == (5, 20)
    for t in range(5):
        a = common.eef20_to_bench(x[t])
        for arm, pose, grip in (("left", left, grip_l), ("right", right, grip_r)):
            np.testing.assert_allclose(a[f"{arm}_ee_pose"][:3], pose[t, :3], atol=1e-5)
            q = a[f"{arm}_ee_pose"][3:]
            assert abs(abs(np.dot(q, pose[t, 3:])) - 1) < 1e-5  # same rotation (up to sign)
            np.testing.assert_allclose(a[f"{arm}_gripper"], [grip[t]], atol=1e-6)


def test_identity_rotation_is_rot6d_identity_with_w_first():
    x = common.eef20([[0, 0, 0, 1, 0, 0, 0]], [1], [[0, 0, 0, 1, 0, 0, 0]], [1])
    np.testing.assert_allclose(x[0, 3:9], [1, 0, 0, 0, 1, 0], atol=1e-6)


def test_minmax_round_trip_pins_rot6d():
    stats = {"min": list(np.arange(20) - 5.0), "max": list(np.arange(20) + 5.0)}
    n = common.MinMax(stats)
    assert n.min[3] == -1 and n.max[18] == 1
    x = np.random.default_rng(1).normal(size=(4, 20)).astype(np.float32)
    np.testing.assert_allclose(n.denormalize(n.normalize(x)), x, atol=1e-5)


def test_unify_index_scatters_left_and_right_arms():
    dst = common.unify_index()
    assert list(dst) == [*range(0, 10), *range(34, 44)]


def test_libero_action_round_trips_through_bench_delta_ee():
    """libero_to_bench inverts libero_action10 given bench policy_io's conversion
    (native = delta_pose / output_max, command = 1 - 2 * gripper)."""
    rng = np.random.default_rng(2)
    native = np.concatenate(
        [
            rng.uniform(-1, 1, (50, 3)),
            rng.uniform(-0.6, 0.6, (50, 3)),
            rng.choice([-1.0, 1.0], (50, 1)),
        ],
        axis=1,
    )
    x = platforms.libero_action10(native)
    assert x.shape == (50, 10)
    for t in range(50):
        a = platforms.libero_to_bench(x[t])
        assert set(a) == {"delta_pose", "gripper"}
        back = np.r_[a["delta_pose"] / platforms.LIBERO_OSC_SCALE, 1 - 2 * a["gripper"]]
        np.testing.assert_allclose(back, native[t], atol=1e-5)


def test_libero_state_matches_the_live_bench_state():
    """Training reads axis-angle from the HDF5, inference gets robosuite's xyzw quaternion."""
    from scipy.spatial.transform import Rotation

    rng = np.random.default_rng(3)
    rot = Rotation.random(4, random_state=4)
    pos, qpos = (
        rng.normal(size=(4, 3)),
        np.stack([rng.uniform(0, 0.04, 4), -rng.uniform(0, 0.04, 4)], 1),
    )
    train = platforms.libero_state10(pos, rot.as_rotvec(), qpos)
    for t in range(4):
        live = platforms.LIBERO.live_state(
            {"ee_pose": np.r_[pos[t], rot[t].as_quat()], "gripper_qpos": qpos[t]}
        )
        np.testing.assert_allclose(live[0], train[t], atol=1e-5)
    assert train[:, 9].min() >= -1 and train[:, 9].max() <= 1


def test_robodojo_moves_poses_into_the_arm_base_and_back():
    """Training sees each arm's link6 pose in its robot-base frame (upstream OpenWAM, as in
    pretraining); the bench `ee` action goes back to the environment frame of the native IK."""
    from openwam.dataloader.robodojo_contract import arx_x5_calibration
    from openwam.dataloader.utils.poses import env_relative_world_to_robot_base

    rng = np.random.default_rng(5)
    cal = arx_x5_calibration()["arms"]
    state = {}
    for arm in ("left", "right"):
        base = np.asarray(cal[arm]["base_pos_relative_to_env_origin"])
        state[f"{arm}_ee_pose"] = np.r_[base + rng.normal(0, 0.2, 3), random_wxyz(rng, 1)[0]]
        state[f"{arm}_gripper"] = rng.uniform(size=1)
    row = platforms.ROBODOJO.live_state(state)[0]
    left_in_base = env_relative_world_to_robot_base(
        state["left_ee_pose"][None],
        cal["left"]["base_pos_relative_to_env_origin"],
        cal["left"]["base_quat_wxyz"],
    )[0]
    np.testing.assert_allclose(row[:3], left_in_base[:3], atol=1e-6)
    action = platforms.ROBODOJO.to_bench(row)
    assert platforms.ROBODOJO.action_type == "ee"
    for arm in ("left", "right"):
        a, s = action[f"{arm}_ee_pose"], state[f"{arm}_ee_pose"]
        np.testing.assert_allclose(a[:3], s[:3], atol=1e-5)
        assert abs(abs(np.dot(a[3:], s[3:])) - 1) < 1e-5
        np.testing.assert_allclose(action[f"{arm}_gripper"], state[f"{arm}_gripper"], atol=1e-6)


def test_robodojo_state_matches_upstream_reader(tmp_path):
    """Same 20-d vector as upstream read_calibrated_eef20 on a RoboDojo-layout episode."""
    import h5py
    from openwam.dataloader.robodojo import read_calibrated_eef20
    from openwam.dataloader.robodojo_contract import arx_x5_calibration

    rng = np.random.default_rng(6)
    path = tmp_path / "episode_0000000.hdf5"
    with h5py.File(path, "w") as f:
        for arm, x in (("left", -0.3), ("right", 0.3)):
            pos = np.array([x, -0.35, 0.92]) + rng.normal(0, 0.05, (8, 3))
            f[f"state/{arm}_ee_poses"] = np.concatenate([pos, random_wxyz(rng, 8)], 1)
            f[f"state/{arm}_ee_joint_states"] = rng.uniform(size=(8, 1))
    with h5py.File(path, "r") as f:
        ours = platforms.ROBODOJO.read_state(f, 0, 8)
        np.testing.assert_allclose(ours, read_calibrated_eef20(f, arx_x5_calibration()), atol=1e-6)


def test_stats_name_the_platform_and_old_files_are_robotwin(tmp_path):
    old = tmp_path / "old.npy"
    np.save(old, {"eef": {"min": [0.0] * 20, "max": [1.0] * 20}})
    n = common.Normalizers(old)
    assert n.platform.name == "robotwin" and n.state is n.action
    new = tmp_path / "new.npy"
    common.save_stats(new, platforms.LIBERO, ([-1.0] * 10, [1.0] * 10), ([0.0] * 10, [2.0] * 10))
    n = common.Normalizers(new)
    assert n.platform.name == "libero" and n.state is not n.action
    assert n.action.min[3] == -1 and n.state.max[0] == 2
    assert list(common.unify_index(n.platform)) == list(range(10))


def test_observation_check_names_what_is_missing():
    with pytest.raises(ValueError, match="libero"):
        platforms.check_observation(platforms.LIBERO, {"head": None}, {"left_ee_pose": None})
    platforms.check_observation(
        platforms.LIBERO, {"front": 0, "wrist": 0}, {"ee_pose": 0, "gripper_qpos": 0}
    )


def test_gr1_eef33_ik_round_trip_and_bench_actions():
    from xsteer_learn.methods.planexec.openwam_s1 import gr1_kinematics as K

    kin = K.GR1Kinematics()
    rng = np.random.default_rng(0)
    row = np.zeros(44)
    row[K.J44["left_arm"]] = [0.0, 0.1, 0.0, -2.0, 0.0, 0.0, 0.0]
    row[K.J44["right_arm"]] = [0.0, -0.1, 0.0, -2.0, 0.0, 0.0, 0.0]
    row[K.J44["left_hand"]] = rng.uniform(-1.5, 1.5, 6)
    row[K.J44["right_hand"]] = rng.uniform(-1.5, 1.5, 6)
    e = kin.joint44_to_eef33(row[None])[0]
    assert e.shape == (33,) and np.allclose(e[9:15], row[K.J44["left_hand"]], atol=1e-6)
    seed = {a: row[K.J44[a]] + 0.05 for a in ("left_arm", "right_arm")}
    sol, ok, pe, _ = kin.solve(e, seed)
    assert ok and pe < 2e-3
    state = {"left_joint_pos": seed["left_arm"], "right_joint_pos": seed["right_arm"]}
    (act,) = platforms.ROBOCASA_GR1.to_bench_chunk(e[None], state)
    assert set(act) == {
        "left_joint_pos",
        "right_joint_pos",
        "left_gripper",
        "right_gripper",
        "waist_joint_pos",
    }
    assert np.allclose(act["right_gripper"], e[24:30]) and np.allclose(
        act["waist_joint_pos"], e[30:33]
    )
    # robocasa's LeRobot hand state: gripper qpos [0, 1, 4, 6, 8, 10], reversed
    assert np.array_equal(K.hand6_from_qpos(np.arange(11.0)), [10, 8, 6, 4, 1, 0])
    assert (
        platforms.ROBOCASA_GR1.rot6d_dims == K.ROT6D_DIMS
        and platforms.ROBOCASA_GR1.unify_map == K.UNIFY_MAP
    )


def test_prefix_mask_rules():
    s_video, s_action = 4, 2
    base = torch.zeros((s_video + s_action,) * 2, dtype=torch.bool)
    base[:s_video, :s_video] = True  # video sees video
    base[s_video:, :] = True  # action sees all
    valid = torch.tensor([[True, True, False], [False, False, False]])
    m = prefix_mask(base, s_video, valid)
    assert m.shape == (2, 1, 9, 9)
    pre, act = slice(4, 7), slice(7, 9)
    # the upstream blocks are kept
    assert torch.equal(m[0, 0, :4, :4], base[:4, :4]) and torch.equal(
        m[0, 0, act, :4], base[4:, :4]
    )
    assert torch.equal(m[0, 0, :4, act], base[:4, 4:])
    # every query sees its sample's valid prefix tokens only
    assert m[0, 0, :, 4:6].all() and not m[0, 0, :4, 6].any() and not m[1, 0, :4, pre].any()
    assert m[0, 0, act, 4:6].all()
    # prefix queries see only prefix keys
    assert not m[:, 0, pre, :4].any() and not m[:, 0, pre, act].any()
    # a padded prefix row is never empty
    assert m[1, 0, 4, 4] and m[0, 0, 6, 6]  # (padded tokens are never anyone else's key)
    assert m.any(dim=-1).all()
    assert torch.equal(
        expand_valid(valid, 2)[0], torch.tensor([True, True, True, True, False, False])
    )


def test_prefix_rope_puts_images_before_frame_zero_on_the_head_rows():
    from openwam.model.video_backbone.wan.models.dit import precompute_freqs_cis_3d

    class Dit:
        freqs = precompute_freqs_cis_3d(128)

    f, h, w = Dit.freqs
    rope = prefix_rope(Dit, 2, 8, 10, "cpu")
    assert rope.shape == (2 * 8 * 10, 1, f.shape[1] + h.shape[1] + w.shape[1])
    first = rope[0, 0, : f.shape[1]]  # image 0 -> frame -2
    assert torch.allclose(first, f[2].conj()) and torch.allclose(
        first * f[2], torch.ones_like(first)
    )
    last = rope[-1, 0]  # image 1 (frame -1), row 7, column 9
    assert torch.allclose(last[: f.shape[1]], f[1].conj())
    assert torch.allclose(last[f.shape[1] : f.shape[1] + h.shape[1]], h[7])
    assert torch.allclose(last[f.shape[1] + h.shape[1] :], w[9])


def test_robocasa365_vectors_match_upstream_conversion_and_bridge():
    """state19/action15 as upstream's client builds them; to_bench = upstream's bridge."""
    from benchmarks.utils.action_conversion import (
        binarize_robocasa_action12,
        quat_xyzw_to_rot6d,
        robocasa_state_to_eef10,
    )

    rng = np.random.default_rng(0)
    xyzw = lambda n: random_wxyz(rng, n)[:, [1, 2, 3, 0]]  # noqa: E731
    state16 = np.concatenate(
        [
            rng.normal(size=(4, 3)),
            xyzw(4),
            rng.normal(size=(4, 3)) * 0.3,
            xyzw(4),
            rng.uniform(0, 0.05, size=(4, 1)),
            -rng.uniform(0, 0.05, size=(4, 1)),
        ],
        1,
    )
    s19 = platforms.rc365_state19(state16)
    for t in range(4):
        ref = np.r_[
            robocasa_state_to_eef10(state16[t, 7:10], state16[t, 10:14], state16[t, 14:16]),
            state16[t, :3],
            quat_xyzw_to_rot6d(state16[t, 3:7]),
        ]
        np.testing.assert_allclose(s19[t], ref, atol=1e-6)
        live = {
            "base_pose": state16[t, :7],
            "ee_pose": state16[t, 7:14],
            "gripper_qpos": state16[t, 14:16],
        }
        np.testing.assert_allclose(platforms.rc365_live_state(live)[0], s19[t], atol=1e-6)
    action12 = np.c_[
        rng.uniform(-1, 1, (6, 4)),
        [-1, 1, -1, 1, -1, 1],
        rng.uniform(-1, 1, (6, 3)),
        rng.uniform(-0.5, 0.5, (6, 3)),
        [1, -1, 0, 1, -1, 1],
    ]
    a15 = platforms.rc365_action15(action12)
    for r12, r15 in zip(action12, a15, strict=False):
        b = platforms.rc365_to_bench(r15)
        # bench policy_io: delta / output_max, 1 - 2 * gripper, base, mode (>= 0.5 -> base)
        env = np.r_[
            b["delta_pose"] / platforms.RC365_OSC_SCALE,
            1 - 2 * b["gripper"],
            b["base_motion"],
            1.0 if b["base_mode"][0] >= 0.5 else -1.0,
        ]
        ref = binarize_robocasa_action12(np.r_[r12[5:11], r12[11], r12[0:4], r12[4]])
        np.testing.assert_allclose(env, ref, atol=1e-6)


def test_robocasa365_proprio_and_actions_use_separate_unify_slots():
    spec = platforms.get("robocasa365")
    assert list(common.unify_index(spec)) == list(range(10)) + list(range(68, 73))
    assert list(common.unify_index(spec, state=True)) == list(range(10)) + list(range(68, 77))
    assert list(common.unify_index(platforms.ROBOTWIN, state=True)) == list(
        common.unify_index(platforms.ROBOTWIN)
    )


def test_layout4_keeps_the_head_slot_and_splits_the_bottom_in_three():
    from PIL import Image

    colors = {
        "head_camera": (255, 0, 0),
        "wrist_camera": (0, 255, 0),
        "left_camera": (0, 0, 255),
        "right_camera": (255, 255, 0),
    }
    frames = {k: Image.new("RGB", (256, 256), c) for k, c in colors.items()}
    img = np.asarray(common.layout_frame(frames, platforms.LAYOUT4))
    assert img.shape == (common.HEIGHT, common.WIDTH, 3)
    assert (img[:256] == colors["head_camera"]).all()
    for (lo, hi), slot in zip(
        ((0, 107), (107, 213), (213, 320)), platforms.LAYOUT4[1:], strict=False
    ):
        assert (img[256:, lo:hi] == colors[slot]).all()
    del frames["left_camera"]
    assert (np.asarray(common.layout_frame(frames, platforms.LAYOUT4))[256:, 107:213] == 0).all()
