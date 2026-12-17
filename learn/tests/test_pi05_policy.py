import numpy as np
import pytest

from xsteer_learn.methods.pi05_openpi.conditioning import inference_state
from xsteer_learn.methods.pi05_openpi.configuration import recipe
from xsteer_learn.methods.pi05_openpi.policy import StatefulPolicy, action_commands


def test_libero_quaternion_branch_is_not_canonicalized():
    theta = 4.0
    pose = np.array([1.0, 2.0, 3.0, np.cos(theta / 2), np.sin(theta / 2), 0.0, 0.0])
    state = inference_state("libero", {"ee_pose": pose, "gripper_qpos": [0.02, -0.02]})
    np.testing.assert_allclose(state[3:6], [theta, 0, 0], atol=1e-6)
    assert state.shape == (8,)


def test_native_action_roundtrip_and_joint_gripper_conventions():
    raw = np.array([[0.5, -0.5, 1.0, 0, 0, 0, -1.0]], dtype=np.float32)
    result = action_commands("libero", raw, np.zeros(8))[0]
    np.testing.assert_allclose(result["delta_pose"], raw[0, :6] * [0.05, 0.05, 0.05, 0.5, 0.5, 0.5])
    assert result["gripper"][0] == 1
    joints = action_commands("robotwin", np.ones((1, 14)), np.arange(14))[0]
    np.testing.assert_array_equal(joints["left_joint_pos"], np.arange(6) + 1)
    assert joints["left_gripper"][0] == 1


def test_canvas_policy_requires_task_text_and_uses_its_separate_image():
    policy = StatefulPolicy.__new__(StatefulPolicy)
    policy.platform = "libero"
    policy.spec = recipe("libero", "task_canvas")
    obs = {
        "platform": "libero",
        "state": {"ee_pose": [0, 0, 0, 1, 0, 0, 0], "gripper_qpos": [0, 0]},
        "images": {"front": np.zeros((4, 4, 3), np.uint8), "wrist": np.zeros((4, 4, 3), np.uint8)},
        "steer": {
            "text": {"level": "task", "content": "Overall instruction"},
            "canvas": {"image_jpeg": b"fixed-stage-canvas"},
        },
    }
    batch = policy.batch_from_observation(obs)
    assert batch["prompt"] == ["Overall instruction"]
    assert batch["canvas"] == [b"fixed-stage-canvas"]
    obs["steer"]["text"]["level"] = "subtask"
    with pytest.raises(ValueError, match="Requires task"):
        policy.batch_from_observation(obs)
