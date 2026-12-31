"""RoboTwin adapter: execute native EE actions. Each episode resets from its seed."""
import numpy as np
from evaluation.actions import quantiles
from evaluation.plan import check

PLATFORM = "robotwin"
WINDOW, CHUNK, ACTIONS_PER_FRAME = 64, 2, 16
SIZE = (224, 288)
CAMERAS = {"head": "observation.images.cam_high",
           "left_wrist": "observation.images.cam_left_wrist",
           "right_wrist": "observation.images.cam_right_wrist"}
SLOTS = list(range(7)) + [28] + list(range(7, 14)) + [29]
ACTION = "ee"
RESIZE_AREA = False


def statistics(data):
    check(data["method"] == "abs", "Expected RoboTwin abs statistics")
    return quantiles(data, ["hand", "effector"], list(range(14)) + [28, 29])


def command(a, initial):
    from scipy.spatial.transform import Rotation
    result = {}
    for i, arm in enumerate(("left", "right")):
        rel = a[8 * i:8 * i + 8]
        ref = initial[arm + "_ee_pose"]
        quat = (Rotation.from_quat(ref[3:7]) * Rotation.from_quat(rel[3:7])).as_quat()
        result[arm + "_ee_pose"] = np.r_[ref[:3] + rel[:3], quat]
        result[arm + "_gripper"] = np.clip(rel[7:8], 0., 1.)
    return result


def plan_status(fn):
    def wrapped(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except RuntimeError as error:
            if str(error) != "Fail to parameterize path":
                raise
            return {"status": "Fail"}
    return wrapped


def environment():
    from platforms.robotwin.adapter import RoboTwinAdapter
    from platforms.robotwin.policy_io import RoboTwinPolicyIO

    class FrozenEE(RoboTwinAdapter):
        planned_robot = None

        def check_success(self, entry):
            if entry.split.value == "standard":
                return {"success": bool(self.env.eval_success or self.env.check_success()), "rubric": {}}
            return super().check_success(entry)

        def step(self, action):
            check(action.shape == (16,) and np.isfinite(action).all(), "Invalid EE action")
            with self.runtime():
                from envs.robot.planner import build_oracle_planners
                import mplib
                # Planners execute predicted poses only. No expert task check runs here.
                if self.planned_robot is not self.env.robot:
                    mplib.set_global_seed(self.seed)
                    build_oracle_planners(self.env.robot, self.env.scene)
                    if self.entry.split.value == "standard":
                        for planner in (self.env.robot.left_planner, self.env.robot.right_planner):
                            planner.plan_path = plan_status(planner.plan_path)
                    self.planned_robot = self.env.robot
                self.env.take_action(action, action_type="ee")
                return self._policy_obs()

    class EEIO(RoboTwinPolicyIO):
        embodiment = RoboTwinPolicyIO.embodiment.model_copy(update={"action_types": ["ee"]})

        def standard_observation(self, obs):
            common = super().standard_observation(obs)
            for arm in ("left", "right"):
                common["state"][arm + "_ee_pose"] = np.asarray(obs["endpose"][arm + "_endpose"])
            return common

        def action_from_standard(self, action):
            return np.concatenate([action[arm + "_" + field] for arm in ("left", "right")
                                   for field in ("ee_pose", "gripper")])

    env = FrozenEE()
    return env, EEIO(env)
