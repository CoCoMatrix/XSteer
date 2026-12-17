from types import SimpleNamespace

import numpy as np
import pytest

from platforms.libero.adapter import LiberoAdapter
from platforms.robocasa_gr1.adapter import RoboCasaGR1Adapter
from platforms.robotwin.adapter import RoboTwinAdapter


@pytest.mark.parametrize(
    ("platform", "key"),
    [
        ("libero", "robot0_eef_quat"),
        ("robocasa365", "robot0_eef_quat_site"),
        ("robocasa_gr1", "robot0_left_eef_quat"),
    ],
)
def test_policy_quaternions_are_wxyz(platform, key):
    xyzw = np.array([0.1, 0.2, 0.3, np.sqrt(0.86)])
    raw = {key: xyzw.copy(), "robot0_joint_pos": np.ones(7)}
    expected = xyzw[[3, 0, 1, 2]]
    if platform == "libero":
        adapter = LiberoAdapter()
        adapter.entry = SimpleNamespace(instruction="move the bowl")
        raw.update(
            agentview_image=np.zeros((2, 2, 3), dtype=np.uint8),
            robot0_eye_in_hand_image=np.zeros((2, 2, 3), dtype=np.uint8),
            robot0_gripper_qpos=np.zeros(2),
            robot0_eef_pos=np.zeros(3),
        )
        policy = adapter.policy_observation(raw)["proprio"]
    else:
        sensors = {name: SimpleNamespace(modality="robot0_proprio") for name in raw}
        raw["robot0_proprio-state"] = np.r_[xyzw, raw["robot0_joint_pos"]]
        if platform == "robocasa365":
            robocasa = pytest.importorskip("robocasa")
            if hasattr(robocasa, "Tabletop"):
                pytest.skip("Requires the RoboCasa365 runtime")
            from platforms.robocasa365.adapter import RoboCasa365Adapter

            adapter = RoboCasa365Adapter()
            adapter.env = SimpleNamespace(_observables=sensors)
        else:
            pytest.importorskip("robosuite")
            adapter = RoboCasaGR1Adapter()
            adapter.env = gr1_env(sensors)
            adapter._instruction = "move the bottle"
            adapter.frame = lambda: None
        policy = adapter._policy_obs(raw)
        np.testing.assert_array_equal(
            policy["robot0_proprio-state"], np.r_[expected, raw["robot0_joint_pos"]]
        )
    np.testing.assert_array_equal(policy[key], expected)
    np.testing.assert_array_equal(raw[key], xyzw)


def gr1_env(sensors):
    quarter_turn_z = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    quarter_turn_x = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    model = SimpleNamespace(
        base=SimpleNamespace(correct_naming=lambda name: name),
        eef_name={"left": "left_palm", "right": "right_palm"},
    )
    robot = SimpleNamespace(eef_site_id={"left": 0, "right": 1}, robot_model=model)
    hand_rotations = {"left_palm": quarter_turn_z, "right_palm": quarter_turn_z @ quarter_turn_x}
    data = SimpleNamespace(
        site_xpos=np.array([[1, 4, 3], [0, 2, 3]]),
        site_xmat=np.stack((quarter_turn_z @ quarter_turn_x, quarter_turn_z)).reshape(2, 9),
        get_site_xpos=lambda name: np.array([1, 2, 3]),
        get_site_xmat=lambda name: quarter_turn_z,
        get_body_xmat=hand_rotations.__getitem__,
    )
    return SimpleNamespace(robots=[robot], sim=SimpleNamespace(data=data), _observables=sensors)


def test_gr1_expresses_each_hand_in_the_rotated_base_frame():
    pytest.importorskip("robosuite")
    adapter = RoboCasaGR1Adapter()
    adapter._instruction = "move the bottle"
    adapter.frame = lambda: None
    c = np.sqrt(0.5)
    identity = np.array([1, 0, 0, 0])
    quarter_turn_x = np.array([c, c, 0, 0])
    expected = {
        "robot0_base_to_left_eef_pos": [2, 0, 0],
        "robot0_base_to_right_eef_pos": [0, 1, 0],
        "robot0_base_to_left_eef_quat": identity,
        "robot0_base_to_right_eef_quat": quarter_turn_x,
        "robot0_base_to_left_eef_quat_site": quarter_turn_x,
        "robot0_base_to_right_eef_quat_site": identity,
    }
    raw = {key: np.zeros(len(value)) for key, value in expected.items()}
    sensors = {name: SimpleNamespace(modality="robot0_proprio") for name in raw}
    raw["robot0_proprio-state"] = np.concatenate(list(raw.values()))
    adapter.env = gr1_env(sensors)
    policy = adapter._policy_obs(raw)
    for key, value in expected.items():
        np.testing.assert_allclose(policy[key], value, atol=1e-7)
    np.testing.assert_allclose(
        policy["robot0_proprio-state"], np.concatenate(list(expected.values())), atol=1e-7
    )


def test_robotwin_step_keeps_rgb_and_proprio_but_removes_camera_calibration(tmp_path):
    adapter = RoboTwinAdapter(upstream=tmp_path)
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    calibration = dict(
        intrinsic_cv=np.eye(3),
        extrinsic_cv=np.eye(4)[:3],
        cam2world_gl=np.eye(4),
    )
    raw = {
        "observation": {
            camera: dict(rgb=rgb, **calibration) for camera in ("head_camera", "left_camera")
        },
        "joint_action": {"left_arm": np.arange(6)},
    }
    adapter.env = SimpleNamespace(take_action=lambda *args, **kwargs: None, get_obs=lambda: raw)

    policy = adapter.step(np.zeros(14))

    assert policy["joint_action"] is raw["joint_action"]
    for camera, fields in policy["observation"].items():
        assert set(fields) == {"rgb"}
        assert fields["rgb"] is rgb
        assert set(raw["observation"][camera]) == {"rgb", *calibration}
