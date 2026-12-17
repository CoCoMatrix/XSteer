"""Per-platform conventions of the OpenWAM S1, shared by prepare.py, data.py and infer.py.

Everything that differs between simulation platforms lives in one PlatformSpec, so training
(raw data -> model vectors) and inference (bench observation -> model vectors -> bench
action) cannot drift apart. The platform is chosen once, by prepare.py, and travels with the
data: prepare writes it into normalization_stats.npy ("platform"), the trainer copies that
file into the checkpoint, and inference reads it back from there. Files without the key are
RoboTwin (everything trained before platforms existed).

Vectors per platform (before min-max normalization and the 80-d unify scatter):
- robotwin: 20-d absolute end effector of both arms (xyz + rot6d + gripper per arm), the
  same vector for proprio and actions; an action is the state of the next row (upstream
  RoboTwinDataset). Bench action type "ee".
- libero: upstream OpenWAM's canonical LIBERO (openwam/dataloader/libero.py and
  benchmarks/libero): proprio is the achieved 10-d end effector (xyz + rot6d of the
  pose + gripper open scale in [-1, 1]); an action is LIBERO's native normalized OSC
  command of the same row as [delta xyz, rot6d(Exp(delta axis-angle)), gripper open
  command], with its own normalization stats. Bench action type "delta_ee".
- robodojo: upstream OpenWAM's RoboDojo sim reader (openwam/dataloader/robodojo.py): 20-d
  like robotwin (action = next row's achieved state), but each arm's link6 pose is first
  moved from the environment frame (what RoboDojo records and bench reports / takes) into
  that arm's robot-base frame (dual-X5 calibration), as in OpenWAM's pretraining; actions
  go back to the environment frame for bench "ee" (native IK). Gripper 0 closed, 1 open.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# L layout slots (top, bottom left, bottom right) of upstream assemble_multiview_layout; a
# slot a platform leaves out is black.
LAYOUT = ("head_camera", "left_camera", "right_camera")
# 4-slot layout (common.layout_frame): the head on top as in LAYOUT, three cameras below it
LAYOUT4 = ("head_camera", "wrist_camera", "left_camera", "right_camera")


@dataclass(frozen=True)
class PlatformSpec:
    name: str
    dim: int  # raw state / action width
    unify_map: tuple[str, ...]  # raw dims -> slots of the 80-d unified vector
    rot6d_dims: tuple[int, ...]  # raw dims pinned to [-1, 1] by the normalizer
    cameras: dict[str, str]  # layout slot -> bench standard camera (missing slots are black)
    state_keys: tuple[str, ...]  # bench state keys live_state reads
    action_type: str  # bench action type of to_bench
    action_is_next_state: bool  # robotwin: targets are next-row states, one stats block
    locate: Callable[[str, dict], tuple[str, str]]  # (raw_root, stage) -> (hdf5, group)
    length: Callable[[Any], int]  # rows of an episode group
    read_state: Callable[[Any, int, int], np.ndarray]  # (group, start, end) -> (n, dim)
    read_action: Callable[[Any, int, int], np.ndarray] | None  # None: next states
    read_frames: Callable[[Any, int], dict[str, Image.Image]]  # (group, row) -> {slot: PIL}
    live_state: Callable[[dict], np.ndarray]  # bench state -> (1, dim)
    to_bench: Callable[[np.ndarray], dict] | None  # one denormalized action row -> bench action
    # (rows (n, dim), bench state) -> n bench actions, for actions that need the current
    # state (robocasa_gr1: IK seeded at the current joints, each row seeding the next)
    to_bench_chunk: Callable[[np.ndarray, dict], list] | None = None
    layout: tuple[str, ...] = LAYOUT  # slots of the model frame (common.layout_frame)
    # proprio where it is not the action's vector (robocasa365): its own unify slots and rot6d
    # dims; None = the action's
    state_unify_map: tuple[str, ...] | None = None
    state_rot6d_dims: tuple[int, ...] | None = None
    # (group, rows) -> [{slot: PIL}] per row, for platforms whose frames are decoded from
    # video per window (robocasa365) instead of read per row with read_frames
    read_window_frames: Callable[[Any, list], list] | None = None


def decode(data) -> Image.Image:
    import io

    return Image.open(io.BytesIO(bytes(data))).convert("RGB")


# ---------------------------------------------------------------------------- rotations


def _rot6d_from_quat_wxyz(q) -> np.ndarray:
    from openwam.dataloader.utils.poses import quat_wxyz_to_rot6d

    return quat_wxyz_to_rot6d(np.asarray(q, dtype=np.float64).reshape(-1, 4))


def _quat_wxyz_from_rot6d(r6d) -> np.ndarray:
    from openwam.dataloader.utils.poses import rot6d_to_quat_wxyz

    q = rot6d_to_quat_wxyz(np.asarray(r6d, dtype=np.float64).reshape(-1, 6))
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _rot6d_from_rotvec(v) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    xyzw = Rotation.from_rotvec(np.asarray(v, dtype=np.float64).reshape(-1, 3)).as_quat()
    return _rot6d_from_quat_wxyz(xyzw[:, [3, 0, 1, 2]])


def _rotvec_from_rot6d(r6d) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    wxyz = _quat_wxyz_from_rot6d(r6d)
    return Rotation.from_quat(wxyz[:, [1, 2, 3, 0]]).as_rotvec()


# ----------------------------------------------------------------------------- robotwin

ROBOTWIN_ARMS = ("left", "right")


def eef20(left_pose, left_grip, right_pose, right_grip) -> np.ndarray:
    """(T, 7) xyz + wxyz poses and (T,) grippers of both arms -> (T, 20)."""
    parts = []
    for pose, grip in ((left_pose, left_grip), (right_pose, right_grip)):
        pose = np.asarray(pose, dtype=np.float64).reshape(-1, 7)
        grip = np.asarray(grip, dtype=np.float64).reshape(-1, 1)
        parts += [pose[:, :3], _rot6d_from_quat_wxyz(pose[:, 3:7]), grip]
    return np.concatenate(parts, axis=-1).astype(np.float32)


def eef20_to_bench(row: np.ndarray) -> dict:
    """One 20-d row -> a bench `ee` action (xyz + wxyz pose, gripper opening in [0, 1])."""
    action = {}
    for i, arm in enumerate(ROBOTWIN_ARMS):
        part = np.asarray(row[i * 10 : i * 10 + 10], dtype=np.float64)
        action[f"{arm}_ee_pose"] = np.concatenate([part[:3], _quat_wxyz_from_rot6d(part[3:9])[0]])
        action[f"{arm}_gripper"] = np.clip(part[9:10], 0.0, 1.0)
    return action


def _robotwin_locate(raw_root, stage) -> tuple[str, str]:
    path = (
        Path(raw_root)
        / "new"
        / stage["task"]
        / stage["task"]
        / "aloha_agilex"
        / "data"
        / f"episode_{int(stage['episode']):07d}.hdf5"
    )
    return str(path), ""


def _robotwin_state(f, start, end) -> np.ndarray:
    return eef20(
        f["state/left_ee_poses"][start:end],
        f["state/left_ee_joint_states"][start:end, 0],
        f["state/right_ee_poses"][start:end],
        f["state/right_ee_joint_states"][start:end, 0],
    )


_ROBOTWIN_RAW_CAMERAS = {
    "head_camera": "cam_head",
    "left_camera": "cam_left_wrist",
    "right_camera": "cam_right_wrist",
}

ROBOTWIN = PlatformSpec(
    name="robotwin",
    dim=20,
    unify_map=("0-9", "34-43"),
    rot6d_dims=(3, 4, 5, 6, 7, 8, 13, 14, 15, 16, 17, 18),
    cameras={"head_camera": "head", "left_camera": "left_wrist", "right_camera": "right_wrist"},
    state_keys=("left_ee_pose", "left_gripper", "right_ee_pose", "right_gripper"),
    action_type="ee",
    action_is_next_state=True,
    locate=_robotwin_locate,
    length=lambda f: len(f["state/left_ee_poses"]),
    read_state=_robotwin_state,
    read_action=None,
    read_frames=lambda f, t: {
        slot: decode(f[f"vision/{key}/colors"][t]) for slot, key in _ROBOTWIN_RAW_CAMERAS.items()
    },
    live_state=lambda s: eef20(
        s["left_ee_pose"], s["left_gripper"], s["right_ee_pose"], s["right_gripper"]
    ),
    to_bench=eef20_to_bench,
)

# -------------------------------------------------------------------------- libero

LIBERO_OSC_SCALE = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])  # OSC_POSE output_max
LIBERO_GRIPPER_WIDTH_OPEN = 0.08  # finger separation of a fully open Panda gripper


def libero_open_scale(qpos) -> np.ndarray:
    """(T, 2) finger joint positions -> (T, 1) open scale in [-1, 1] (upstream's convention)."""
    qpos = np.asarray(qpos, dtype=np.float64).reshape(-1, 2)
    width = qpos[:, :1] - qpos[:, 1:2]
    return np.clip(2.0 * width / LIBERO_GRIPPER_WIDTH_OPEN - 1.0, -1.0, 1.0)


def libero_state10(pos, rotvec, qpos) -> np.ndarray:
    """Achieved pose (xyz, axis-angle of robosuite's eef quaternion) + fingers -> (T, 10)."""
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    return np.concatenate(
        [pos, _rot6d_from_rotvec(rotvec), libero_open_scale(qpos)], axis=-1
    ).astype(np.float32)


def libero_action10(actions) -> np.ndarray:
    """(T, 7) native OSC commands (normalized, gripper +1 = close) -> (T, 10)."""
    a = np.asarray(actions, dtype=np.float64).reshape(-1, 7)
    return np.concatenate([a[:, :3], _rot6d_from_rotvec(a[:, 3:6]), -a[:, 6:7]], axis=-1).astype(
        np.float32
    )


def libero_to_bench(row: np.ndarray) -> dict:
    """One 10-d native action -> a bench `delta_ee` action (metric delta, opening in [0, 1]).

    bench's LIBERO policy_io divides delta_pose by the controller's output_max and sends
    1 - 2 * gripper as the native command, so this is the exact inverse of libero_action10.
    """
    row = np.asarray(row, dtype=np.float64)
    native = np.concatenate(
        [np.clip(row[:3], -1, 1), np.clip(_rotvec_from_rot6d(row[3:9])[0], -1, 1)]
    )
    return {
        "delta_pose": native * LIBERO_OSC_SCALE,
        "gripper": np.clip((1.0 + row[9:10]) / 2.0, 0.0, 1.0),
    }


def _libero_live_state(s) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    pose = np.asarray(s["ee_pose"], dtype=np.float64)  # xyz + robosuite quaternion (xyzw)
    return libero_state10(pose[:3], Rotation.from_quat(pose[3:7]).as_rotvec(), s["gripper_qpos"])


def _libero_frames(g, t) -> dict[str, Image.Image]:
    # HDF5 images are in OpenGL orientation; bench observations are upright (only a
    # vertical flip, never a left-right one; bench platforms/libero/README.md).
    return {
        "head_camera": Image.fromarray(np.ascontiguousarray(g["obs/agentview_rgb"][t][::-1])),
        "left_camera": Image.fromarray(np.ascontiguousarray(g["obs/eye_in_hand_rgb"][t][::-1])),
    }


LIBERO = PlatformSpec(
    name="libero",
    dim=10,
    unify_map=("0-9",),
    rot6d_dims=(3, 4, 5, 6, 7, 8),
    cameras={"head_camera": "front", "left_camera": "wrist"},
    state_keys=("ee_pose", "gripper_qpos"),
    action_type="delta_ee",
    action_is_next_state=False,
    locate=lambda raw_root, stage: (
        str(Path(raw_root) / stage["provenance"]["raw_hdf5"]),
        f"data/{stage['provenance']['demo']}",
    ),
    length=lambda g: len(g["actions"]),
    read_state=lambda g, s, e: libero_state10(
        g["obs/ee_pos"][s:e], g["obs/ee_ori"][s:e], g["obs/gripper_states"][s:e]
    ),
    read_action=lambda g, s, e: libero_action10(g["actions"][s:e]),
    read_frames=_libero_frames,
    live_state=_libero_live_state,
    to_bench=libero_to_bench,
)

# ----------------------------------------------------------------------------- robodojo

_RD_CAMERAS = {
    "head_camera": "cam_head",
    "left_camera": "cam_left_wrist",
    "right_camera": "cam_right_wrist",
}


def _rd_calibration() -> dict:
    from openwam.dataloader.robodojo_contract import arx_x5_calibration

    return arx_x5_calibration()["arms"]


def _unit_wxyz(pose) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64).reshape(-1, 7).copy()
    pose[:, 3:] /= np.linalg.norm(pose[:, 3:], axis=1, keepdims=True)
    return pose


def robodojo_eef20(left_pose, left_grip, right_pose, right_grip) -> np.ndarray:
    """(T, 7) environment-frame link6 poses (xyz + wxyz) and (T,) grippers -> (T, 20) in the
    arms' base frames (upstream read_calibrated_eef20)."""
    from openwam.dataloader.utils.poses import env_relative_world_to_robot_base

    cal = _rd_calibration()
    poses = {}
    for arm, pose in (("left", left_pose), ("right", right_pose)):
        c = cal[arm]
        poses[arm] = env_relative_world_to_robot_base(
            _unit_wxyz(pose), c["base_pos_relative_to_env_origin"], c["base_quat_wxyz"]
        )
    return eef20(
        poses["left"],
        np.clip(np.asarray(left_grip, dtype=np.float64), 0.0, 1.0),
        poses["right"],
        np.clip(np.asarray(right_grip, dtype=np.float64), 0.0, 1.0),
    )


def robodojo_to_bench(row: np.ndarray) -> dict:
    """One 20-d base-frame row -> bench `ee` action: environment-frame link6 poses (the
    native IK's target) and gripper openings."""
    from openwam.dataloader.utils.poses import robot_base_to_env_relative_world

    cal = _rd_calibration()
    action = eef20_to_bench(row)  # base-frame poses, clipped grippers
    for arm in ROBOTWIN_ARMS:
        c = cal[arm]
        action[f"{arm}_ee_pose"] = robot_base_to_env_relative_world(
            _unit_wxyz(action[f"{arm}_ee_pose"]),
            c["base_pos_relative_to_env_origin"],
            c["base_quat_wxyz"],
        )[0]
    return action


def _rd_frames(f, t) -> dict[str, Image.Image]:
    # PIL decoding is right for the HF release in basedata (episode attr fix_obs_shift_rgb
    # "...+rgb_jpeg"): its JPEGs hold true RGB, matching preview_video and the annotation's
    # start.jpg. Upstream's cv2.imdecode undoes an R/B swap of an older release and would
    # swap these (checked 2026-11-28: the table turns blue).
    return {slot: decode(f[f"vision/{key}/colors"][t]) for slot, key in _RD_CAMERAS.items()}


ROBODOJO = PlatformSpec(
    name="robodojo",
    dim=20,
    unify_map=("0-9", "34-43"),
    rot6d_dims=ROBOTWIN.rot6d_dims,
    cameras=ROBOTWIN.cameras,
    state_keys=ROBOTWIN.state_keys,
    action_type="ee",
    action_is_next_state=True,
    locate=lambda raw_root, stage: (
        str(Path(raw_root) / stage["task"] / "arx_x5" / "data" / f"{stage['episode']}.hdf5"),
        "",
    ),
    length=lambda f: len(f["state/left_ee_poses"]),
    read_state=lambda f, s, e: robodojo_eef20(
        f["state/left_ee_poses"][s:e],
        f["state/left_ee_joint_states"][s:e, 0],
        f["state/right_ee_poses"][s:e],
        f["state/right_ee_joint_states"][s:e, 0],
    ),
    read_action=None,
    read_frames=_rd_frames,
    live_state=lambda s: robodojo_eef20(
        s["left_ee_pose"], s["left_gripper"], s["right_ee_pose"], s["right_gripper"]
    ),
    to_bench=robodojo_to_bench,
)

# ------------------------------------------------------------------------- robocasa_gr1


def _gr1_kin():
    from .gr1_kinematics import GR1Kinematics

    global _GR1_KIN
    if _GR1_KIN is None:
        _GR1_KIN = GR1Kinematics()
    return _GR1_KIN


_GR1_KIN = None


def _gr1_locate(raw_root, stage) -> tuple[str, str]:
    import ast

    p = stage["provenance"]
    p = ast.literal_eval(p) if isinstance(p, str) else p
    return (
        str(Path(raw_root) / f"{stage['task']}.hdf5"),
        f"episode_{int(p['lerobot_episode_index']):06d}",
    )


def gr1_live_state(s) -> np.ndarray:
    """bench state -> (1, 33) EEF33 proprio, the conversion's FK of the same joints; hands
    from robosuite's gripper qpos the way robocasa builds the LeRobot state."""
    from .gr1_kinematics import hand6_from_qpos

    e = _gr1_kin().eef33(
        s["left_joint_pos"],
        hand6_from_qpos(s["left_hand_qpos"]),
        s["right_joint_pos"],
        hand6_from_qpos(s["right_hand_qpos"]),
        s["waist_joint_pos"],
    )
    return e[None].astype(np.float32)


def gr1_to_bench_chunk(rows, state) -> list[dict]:
    """(n, 33) EEF33 actions -> bench `joint` actions: arm joints by IK (upstream
    solve_eef33, seeded at the current joints, then at the previous row's solution; a row
    that does not converge holds the previous target, as upstream's hold_on_failure), the
    Fourier hand commands (action convention, passed through, bench clips to [-3, 3]) and the
    waist target."""
    kin = _gr1_kin()
    seed = {
        "left_arm": np.asarray(state["left_joint_pos"], dtype=np.float64),
        "right_arm": np.asarray(state["right_joint_pos"], dtype=np.float64),
    }
    out = []
    for row in np.asarray(rows, dtype=np.float64):
        sol, ok, _, _ = kin.solve(row, seed)
        if ok:
            seed = sol
        out.append(
            {
                "left_joint_pos": seed["left_arm"].copy(),
                "right_joint_pos": seed["right_arm"].copy(),
                "left_gripper": row[9:15].copy(),
                "right_gripper": row[24:30].copy(),
                "waist_joint_pos": row[30:33].copy(),
            }
        )
    return out


ROBOCASA_GR1 = PlatformSpec(
    name="robocasa_gr1",
    dim=33,
    unify_map=("0-8", "10-15", "34-42", "44-49", "68-70"),  # upstream robocasa_gr1.yaml
    rot6d_dims=tuple(range(3, 9)) + tuple(range(18, 24)),
    cameras={"head_camera": "head"},  # egoview; the bottom slots stay black (upstream layout)
    state_keys=(
        "left_joint_pos",
        "right_joint_pos",
        "waist_joint_pos",
        "left_hand_qpos",
        "right_hand_qpos",
    ),
    action_type="joint",
    action_is_next_state=False,  # actions are the teleop commands, proprio has its own stats
    locate=_gr1_locate,
    length=lambda g: len(g["ego_view"]),
    read_state=lambda g, s, e: np.asarray(g["eef33_state"][s:e], dtype=np.float32),
    read_action=lambda g, s, e: np.asarray(g["eef33_action"][s:e], dtype=np.float32),
    read_frames=lambda g, t: {"head_camera": decode(g["ego_view"][t])},
    live_state=gr1_live_state,
    to_bench=None,
    to_bench_chunk=gr1_to_bench_chunk,
)

# -------------------------------------------------------------------------- robocasa365
# Upstream OpenWAM's compact RoboCasa365 representation (openwam/dataloader/robocasa365.py,
# benchmarks/robocasa365): proprio 19 = base-relative eef xyz + rot6d + gripper open scale,
# world base xyz + rot6d; action 15 = native normalized OSC delta xyz + rot6d(Exp(delta
# rotvec)) + open command (-gripper_close) + base vx/vy/vyaw/torso + control mode, same row.
# rc365_state19 / rc365_action15 reproduce OpenWAM/RoboCasa365 (HF) from the official
# LeRobot rows to < 3e-7 (checked 2026-12-01 on 12 atomic episodes). Unlike upstream the
# frame has four cameras (LAYOUT4: center on top; wrist, left, right below).

RC365_GRIPPER_WIDTH_OPEN = 0.1  # upstream _RC365_GRIPPER_WIDTH_OPEN
RC365_OSC_SCALE = np.array([0.05, 0.05, 0.05, 0.5, 0.5, 0.5])  # PandaOmron OSC output_max
_RC365_VIDEO = {
    "head_camera": "observation.images.robot0_agentview_center",
    "wrist_camera": "observation.images.robot0_eye_in_hand",
    "left_camera": "observation.images.robot0_agentview_left",
    "right_camera": "observation.images.robot0_agentview_right",
}


def _rot6d_from_quat_xyzw(q) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(-1, 4)
    return _rot6d_from_quat_wxyz(q[:, [3, 0, 1, 2]])


def rc365_state19(state16) -> np.ndarray:
    """(T, 16) LeRobot observation.state (base xyz, base quat xyzw, eef xyz and quat xyzw
    relative to the base, finger qpos 2) -> (T, 19)."""
    s = np.asarray(state16, dtype=np.float64).reshape(-1, 16)
    width = s[:, 14:15] - s[:, 15:16]
    grip = np.clip(2.0 * width / RC365_GRIPPER_WIDTH_OPEN - 1.0, -1.0, 1.0)
    return np.concatenate(
        [
            s[:, 7:10],
            _rot6d_from_quat_xyzw(s[:, 10:14]),
            grip,
            s[:, 0:3],
            _rot6d_from_quat_xyzw(s[:, 3:7]),
        ],
        axis=-1,
    ).astype(np.float32)


def rc365_action15(action12) -> np.ndarray:
    """(T, 12) LeRobot action (base motion 4, control mode, OSC delta xyz, delta rotvec,
    gripper_close) -> (T, 15)."""
    a = np.asarray(action12, dtype=np.float64).reshape(-1, 12)
    return np.concatenate(
        [a[:, 5:8], _rot6d_from_rotvec(a[:, 8:11]), -a[:, 11:12], a[:, 0:4], a[:, 4:5]], axis=-1
    ).astype(np.float32)


def rc365_live_state(s) -> np.ndarray:
    """bench state (ee_pose = robot0_base_to_eef pos + quat xyzw, base_pose = robot0_base pos
    + quat xyzw, gripper_qpos) -> (1, 19), the LeRobot row's own sources."""
    ee = np.asarray(s["ee_pose"], dtype=np.float64).reshape(7)
    base = np.asarray(s["base_pose"], dtype=np.float64).reshape(7)
    fingers = np.asarray(s["gripper_qpos"], dtype=np.float64).reshape(2)
    return rc365_state19(np.concatenate([base, ee, fingers])[None])


def rc365_to_bench(row: np.ndarray) -> dict:
    """One 15-d action -> bench `delta_ee` (+ base_motion, base_mode), upstream's bridge
    (_bridge_action15 + binarize_robocasa_action12): native gripper -a[9] and the control
    mode are thresholded at 0.5 like RoboCasa's gym wrapper; bench sends 1 - 2 * gripper as
    the native command and divides delta_pose by the OSC output_max."""
    row = np.asarray(row, dtype=np.float64)
    native = np.concatenate(
        [np.clip(row[:3], -1, 1), np.clip(_rotvec_from_rot6d(row[3:9])[0], -1, 1)]
    )
    close = -row[9] >= 0.5
    return {
        "delta_pose": native * RC365_OSC_SCALE,
        "gripper": np.array([0.0 if close else 1.0]),
        "base_motion": np.clip(row[10:14], -1, 1),
        "base_mode": np.array([1.0 if row[14] >= 0.5 else 0.0]),
    }


def _rc365_locate(raw_root, stage) -> tuple[str, str]:
    """rc365_convert.py cache: <raw_root>/<task>.hdf5, group <date>/episode_<index:06d>."""
    p = stage["provenance"]
    date = Path(p["registry_key"]).parent.name
    return (
        str(Path(raw_root) / f"{stage['task']}.hdf5"),
        f"{date}/episode_{int(p['episode_index']):06d}",
    )


def rc365_video_path(g, camera_key: str) -> str:
    ep = int(g.attrs["episode_index"])
    return str(
        Path(g.attrs["lerobot_root"])
        / "videos"
        / f"chunk-{ep // int(g.attrs['chunks_size']):03d}"
        / camera_key
        / f"episode_{ep:06d}.mp4"
    )


def decode_rows(path: str, rows: list[int]) -> dict[int, Image.Image]:
    """{row: PIL} of the given frame rows of an mp4, seeking once to the first."""
    import av

    want = sorted(set(rows))
    out: dict[int, Image.Image] = {}
    with av.open(path) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate
        tb = stream.time_base
        container.seek(int(want[0] / rate / tb), stream=stream, backward=True, any_frame=False)
        for frame in container.decode(stream):
            i = int(round(frame.pts * tb * rate))
            if i in want:
                out[i] = frame.to_image()
            if i >= want[-1]:
                break
    missing = [r for r in want if r not in out]
    if missing:
        raise ValueError(f"{path}: frames {missing[:5]} not decoded")
    return out


def _rc365_window_frames(g, rows: list[int]) -> list[dict[str, Image.Image]]:
    decoded = {
        slot: decode_rows(rc365_video_path(g, key), rows) for slot, key in _RC365_VIDEO.items()
    }
    return [{slot: decoded[slot][r] for slot in _RC365_VIDEO} for r in rows]


ROBOCASA365 = PlatformSpec(
    name="robocasa365",
    dim=15,
    unify_map=("0-9", "68-72"),  # upstream robocasa365.yaml unify_action_map
    rot6d_dims=tuple(range(3, 9)),
    cameras={
        "head_camera": "center",
        "wrist_camera": "wrist",
        "left_camera": "left",
        "right_camera": "right",
    },
    state_keys=("ee_pose", "base_pose", "gripper_qpos"),
    action_type="delta_ee",
    action_is_next_state=False,
    locate=_rc365_locate,
    length=lambda g: len(g["state19"]),
    read_state=lambda g, s, e: np.asarray(g["state19"][s:e], dtype=np.float32),
    read_action=lambda g, s, e: np.asarray(g["action15"][s:e], dtype=np.float32),
    read_frames=lambda g, t: _rc365_window_frames(g, [t])[0],
    live_state=rc365_live_state,
    to_bench=rc365_to_bench,
    layout=LAYOUT4,
    state_unify_map=("0-9", "68-76"),  # upstream unify_state_map
    state_rot6d_dims=tuple(range(3, 9)) + tuple(range(13, 19)),
    read_window_frames=_rc365_window_frames,
)

PLATFORMS = {spec.name: spec for spec in (ROBOTWIN, LIBERO, ROBODOJO, ROBOCASA_GR1, ROBOCASA365)}
DEFAULT_PLATFORM = "robotwin"  # data and checkpoints made before platforms existed


def get(name: str | None) -> PlatformSpec:
    name = name or DEFAULT_PLATFORM
    if name not in PLATFORMS:
        raise ValueError(f"unknown platform {name!r}; known: {sorted(PLATFORMS)}")
    return PLATFORMS[name]


def check_observation(spec: PlatformSpec, images: dict, state: dict) -> None:
    """Fail loudly when an observation is not from the platform the checkpoint was trained on."""
    missing = [c for c in spec.cameras.values() if c not in images]
    missing += [k for k in spec.state_keys if k not in state]
    if missing:
        raise ValueError(
            f"observation lacks {missing} that a {spec.name!r} checkpoint reads "
            f"(cameras {sorted(images)}, state {sorted(state)}); is this the right platform?"
        )
