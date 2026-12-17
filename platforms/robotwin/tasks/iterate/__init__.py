"""Physical task variants and native mother tasks used by single-episode Iterate."""

from contextlib import contextmanager, nullcontext
from importlib import import_module

from .perturb import PULSES, Perturbation

REVISED_E_TAG = "eval:robotwin-e-v3"
REVISED_E_VERSION = "robotwin-e-success-v3"


def uses_revised_e_eval(env):
    return getattr(env, "success_eval_version", None) == REVISED_E_VERSION


CHANGED = {
    "CaptiveSlider": "planning_calibration",
    "FittedLid": "planning_calibration",
    "PassageBar": "planning_calibration",
    "DeepBinOrder": "planning_calibration",
    "MountedPeg": "mounted_peg",
    "LongShaftInsertion": "mounted_peg",
    "EccentricPush": "physical_calibration",
    "PullBoard": "physical_calibration",
    "DynamicHandover": "physical_calibration",
    "ToolGeometry": "tool_geometry",
    "HeightCup": "height_cup",
    "SlidingPush": "sliding_push",
    "BimanualTray": "bimanual_tray",
    "ObstacleRoute": "obstacle_route",
    "SlidingCabinet": "planning",
    "PushPullSwitch": "planning",
    "CardPickup": "planning",
    "WallGrasp": "planning",
}


def task_class(entry):
    if "iterate:changed" in entry.factor_tags and entry.task in CHANGED:
        return getattr(import_module(f"{__name__}.{CHANGED[entry.task]}"), entry.task)
    if entry.task in PULSES and {"iterate:N", "iterate:D"}.intersection(entry.factor_tags):
        return getattr(import_module(f"envs.{entry.task}"), entry.task)
    return None


@contextmanager
def count_success_ticks(env, *, track_rubric=True):
    # Native take_action interpolates a policy command over multiple physics ticks.
    original = env.scene.step
    before_step = None
    if uses_revised_e_eval(env) or getattr(env, "contact_fit", False):
        before_step = getattr(env, "before_physics_step", None)

    def step():
        if before_step is not None:
            before_step()
        original()
        env.history_physics_ticks = getattr(env, "history_physics_ticks", 0) + 1
        if track_rubric:
            env.after_step()

    env.scene.step = step
    try:
        yield
    finally:
        env.scene.step = original


def physical_hook(env, entry):
    if "eval:robotwin-native-final-v1" in entry.factor_tags:
        return count_success_ticks(env, track_rubric=False), None
    if "iterate:changed" in entry.factor_tags:
        return count_success_ticks(env), None
    if "iterate:D" in entry.factor_tags:
        pulse = Perturbation(env, entry.task)
        return pulse.attached(), pulse
    return nullcontext(), None
