"""Single-environment ARX X5 adapter using RoboDojo's native evaluation loop.

Actions depend on `control_mode`, a constructor flag:
- "joint" (default): [left six joints, left opening, right six joints, right opening],
  absolute radians and [0, 1] openings.
- "ee": [left ee pose (7), left opening, right ee pose (7), right opening]. The pose is
  the native `<arm>_ee_pose` (end link, xyz + wxyz, the frame of `obs["state"]`) and goes
  to the native IK unchanged, exactly as RoboDojo's own policy clients send it.
Both run at 25 Hz with official interpolation.
Isaac imports are lazy because AppLauncher must run first.
"""

from __future__ import annotations

from copy import deepcopy
from inspect import Parameter, signature
from numbers import Integral
from typing import Any

import numpy as np

from xsteer.platform import (
    Capabilities,
    PlatformAdapter,
    PrivilegedState,
    ResetObject,
    workspace_supported,
)
from xsteer.schema.annotation import CameraModel
from xsteer.schema.suite import SuiteEntry

from .predicates import PREDICATES
from .tasks import TASKS, register

TCP_OFFSET_LINK6_X_M = 0.145
CAMERAS = ["cam_head", "cam_left_wrist", "cam_right_wrist"]
CONTROL_MODES = ("joint", "ee")
# Arm joint limits (rad) from Assets/Robots/x5/X5A.urdf: joints 1-5 are effectively unlimited
# in the sim, the wrist roll (joint 6) stops at +-3.14.
ARM_JOINT_LIMITS = np.array([[-10.0, 10.0]] * 5 + [[-3.14, 3.14]])
IK_CANDIDATES = 32  # all of the native cuRobo IK's seeds
# Native checks that judge the end state of the robot rather than the scene.
FINISH_CHECKS = {
    "all_robot_back_to_origin": "arms_home",
    "is_robot_back_to_origin": "arms_home",
    "is_all_gripper_open": "grippers_open",
}
IK_ATTEMPTS = 3  # fresh random seeds before an arm is held (the native IK fails now and then)


def _finish_checks_in(checks) -> set[str]:
    """FINISH_CHECKS kinds named anywhere in a (nested) native check structure."""
    found: set[str] = set()
    stack = [checks]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if item in FINISH_CHECKS:
                found.add(FINISH_CHECKS[item])
        elif isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return found


def nearest_equivalent(q, ref, limits=ARM_JOINT_LIMITS) -> np.ndarray:
    """q with each revolute joint shifted by whole turns towards ref, staying within limits."""
    q, ref = np.asarray(q, dtype=np.float64), np.asarray(ref, dtype=np.float64)
    turns = np.round((ref - q) / (2 * np.pi))
    out = q + 2 * np.pi * turns
    for j, (lo, hi) in enumerate(limits):
        while out[j] > hi:
            out[j] -= 2 * np.pi
        while out[j] < lo:
            out[j] += 2 * np.pi
        if not lo <= out[j] <= hi:  # no whole-turn shift fits: keep the solver's value
            out[j] = q[j]
    return out


def choose_continuous(candidates, ref, max_jump, limits=ARM_JOINT_LIMITS):
    """Pick the IK solution closest to ref.

    Returns (joints, None) when its largest joint change is at most max_jump, else
    (None, reason): "unreachable" (no solution), "wrist_limit" (only the wrist roll limit
    forces the jump) or "flip" (the arm would swing to another configuration).
    """
    ref = np.asarray(ref, dtype=np.float64)
    if not candidates:
        return None, "unreachable"
    shifted = [nearest_equivalent(q, ref, limits) for q in candidates]
    jumps = [float(np.max(np.abs(q - ref))) for q in shifted]
    best = int(np.argmin(jumps))
    if jumps[best] <= max_jump:
        return shifted[best], None
    free = [nearest_equivalent(q, ref, [[-np.inf, np.inf]] * len(ref)) for q in candidates]
    if min(float(np.max(np.abs(q - ref))) for q in free) <= max_jump:
        return None, "wrist_limit"
    return None, "flip"


class ExternalActions:
    """Reset notification sink; actions come directly from the XSteer caller."""

    def call(self, *, func_name, **kwargs):
        if func_name != "reset":
            raise RuntimeError("Use adapter.step(action); no policy server is attached")


def build_config(task: str, layout_set: int = 0):
    """Load the same ARX configuration as the official evaluator."""
    from pathlib import Path

    from env.global_configs import ROOT_DIR
    from omegaconf import OmegaConf
    from task.RoboDojo.task_registry import task_config_path
    from utils.load_file import load_yaml
    from utils.pipeline_utils import process_config, process_randomization

    root = Path(ROOT_DIR).resolve()
    config_task = TASKS.get(task, task)
    eval_cfg = load_yaml(str(root / "env_cfg/arx_x5.yml"))
    eval_cfg.update(task_name=task, num_envs=1, device_id=0, seed=layout_set, policy_name="xsteer")
    cfg = OmegaConf.create(
        {
            key: load_yaml(str(root / "env_cfg" / key / (eval_cfg["config"][key] + ".yml")))
            for key in ("sim", "scene", "camera", "robot")
        }
    )
    cfg.task_env = load_yaml(task_config_path(str(root / "task/RoboDojo/config"), config_task))
    cfg.eval_cfg = eval_cfg
    cfg = process_randomization(cfg)
    cfg, _ = process_config(cfg, config_task)
    cfg.sim.scene.num_envs = 1
    cfg.sim.seed = [0]
    cfg.camera.default_frequency = eval_cfg["observation"]["collect_freq"]
    cfg.deploy_cfg = {}
    # The native task settings can select a different robot configuration.
    # This action/TCP mapping currently supports exactly two uncoupled X5 arms.
    robots = cfg.robot.robots
    if len(robots) != 2 or any(
        r.get("robot_name") != "x5"
        or r.get("robot_type") != "arm"
        or r.get("coupled", False)
        or r.get("type", "target") != "target"
        for r in robots
    ):
        raise NotImplementedError("RoboDojo adapter requires two uncoupled target X5 arms")
    return cfg


def validate_task_kwargs(task_class, kwargs):
    """Forward explicit task constructor parameters, rejecting swallowed typos.

    RoboDojo's base environment accepts **kwargs, so passing arbitrary keys
    through the factory would silently ignore misspelled task parameters.
    """
    allowed = set()
    for cls in task_class.__mro__:
        if cls.__module__.startswith("env.environment."):
            break
        init = cls.__dict__.get("__init__")
        if init is not None:
            allowed.update(
                name
                for name, param in signature(init).parameters.items()
                if name not in {"self", "config", "app", "resume_state", "model_client"}
                and param.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
            )
    unknown = set(kwargs) - allowed
    if unknown:
        raise ValueError(
            f"Unsupported constructor kwargs for {task_class.__name__}: {sorted(unknown)}"
        )


def as_numpy(value):
    """Copy native numpy/torch data, including GPU tensors, to CPU."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value).copy()


def native_object_poses(layout_manager, env_idx=0):
    """Read labeled instances discovered by RoboDojo, in world coordinates.

    Root poses describe rigid/geometry objects and articulation/garment roots;
    they do not describe articulation joints, deformable or fluid particle state.
    Unlabeled scene fixtures are not reference-plan targets.
    """
    poses, types = {}, {}
    for object_type in layout_manager.object_records_by_type:
        for record in layout_manager.get_layout_records(env_idx, object_type):
            label = record.get("label")
            if label is None:
                continue
            if not isinstance(label, str) or not label or label in poses:
                raise ValueError(f"Object labels must be unique nonempty strings: {label!r}")
            instance = record["inst_name"]
            if object_type in {"Rigid", "Articulation"}:
                pos, quat = layout_manager.get_instance_pose(
                    env_idx=env_idx, inst_name=instance, relative=False
                )
                pose = np.r_[as_numpy(pos).ravel(), as_numpy(quat).ravel()]
            elif object_type in {"Geometry", "Garment"}:
                obj = layout_manager.get_scene_object(env_idx, instance)
                pose = as_numpy(obj.get_state(is_relative=False)["root_pose"]).ravel()
            elif object_type == "Dynamic":
                obj = layout_manager.get_scene_object(env_idx, instance)
                pos, quat = obj.get_world_pose()
                pose = np.r_[as_numpy(pos).ravel(), as_numpy(quat).ravel()]
            elif object_type == "Fluid":
                # A particle set has no root pose; tasks judge it with their own fluid checks.
                continue
            else:
                raise NotImplementedError(f"No native root pose for {object_type} object {label!r}")
            if pose.shape != (7,) or not np.isfinite(pose).all():
                raise RuntimeError(f"Invalid native object pose: {label!r}")
            poses[label], types[label] = pose, object_type
    return poses, types


# Geometric support test for reset evidence: an object is supported by another box when
# their xy footprints overlap and its bbox bottom is no higher than just above the box top,
# while it either sits inside the box (bread in a rack) or straddles its top (resting on it).
SUPPORT_ABOVE, SUPPORT_XY = 0.01, 0.01


def _world_aabb(layout_manager, instance, env_idx=0):
    from transforms3d.quaternions import quat2mat

    pos, quat = layout_manager.get_instance_pose(
        env_idx=env_idx, inst_name=instance, relative=False
    )
    verts = np.asarray(layout_manager.get_instance_bbox_vertices(instance, env_idx), dtype=float)
    world = verts.reshape(-1, 3) @ quat2mat(as_numpy(quat).ravel()).T + as_numpy(pos).ravel()[:3]
    return world.min(0), world.max(0)


def native_reset_objects(env, env_idx=0, previous=None, elapsed=None):
    """Support and speed of every movable labeled object (Rigid / Articulation).

    Isaac exposes no contact graph here, so support is geometric: an object rests on
    the table, on a static Geometry object, or on another movable object that is
    itself supported (xsteer.platform.workspace_supported closes the chain).
    """
    lm = env.scene_manager.layout_manager
    table = env.scene_manager._tables[env_idx]
    t_pos, t_scale = np.asarray(table.position, float), np.asarray(table.scale, float)
    boxes = {"table": (t_pos - t_scale / 2, t_pos + t_scale / 2)}
    movable, workspace = {}, {"table"}
    for kind in ("Rigid", "Articulation", "Geometry"):
        for record in lm.get_layout_records(env_idx, kind):
            label = record.get("label")
            if label is None:
                continue
            boxes[label] = _world_aabb(lm, record["inst_name"], env_idx)
            if kind == "Geometry":
                workspace.add(label)
            else:
                movable[label] = lm.get_scene_object(env_idx, record["inst_name"])
    # Fixed boxes a task adds to the native scene (Motion pedestals and obstacles).
    for box in getattr(env, "motion_boxes", ()):
        boxes[box.name] = tuple(np.asarray(b, float) for b in box.bounds())
        workspace.add(box.name)
    contacts = set()
    for label in movable:
        lo, hi = boxes[label]
        for other, (olo, ohi) in boxes.items():
            if other == label:
                continue
            over = np.all(lo[:2] <= ohi[:2] + SUPPORT_XY) and np.all(hi[:2] >= olo[:2] - SUPPORT_XY)
            # Rotated objects' boxes can dip below the surface they lie on: a box that
            # straddles the support top counts as resting on it.
            low_enough = lo[2] <= ohi[2] + SUPPORT_ABOVE
            if over and low_enough and (lo[2] >= olo[2] - SUPPORT_ABOVE or hi[2] > ohi[2]):
                contacts.add((label, other))
    supported = workspace_supported(contacts, workspace)
    speeds = displacement_speeds(movable, previous, elapsed)
    return {
        label: ResetObject(supported=label in supported, linear_speed=v, angular_speed=w)
        for label, (v, w) in speeds.items()
    }


def movable_poses(env, env_idx=0):
    """World pose (position, wxyz quaternion) of every labeled Rigid / Articulation root."""
    lm = env.scene_manager.layout_manager
    poses = {}
    for kind in ("Rigid", "Articulation"):
        if kind not in lm.object_records_by_type:
            continue
        for record in lm.get_layout_records(env_idx, kind):
            if record.get("label") is not None:
                p, q = lm.get_scene_object(env_idx, record["inst_name"]).get_world_pose()
                poses[record["label"]] = (as_numpy(p).ravel(), as_numpy(q).ravel())
    return poses


def rotation_angle(q0, q1):
    """Angle (rad) between two wxyz quaternions; atan2 form stays exact for tiny angles."""
    q0, q1 = q0 / np.linalg.norm(q0), q1 / np.linalg.norm(q1)
    w0, v0, w1, v1 = q0[0], q0[1:], q1[0], q1[1:]
    w = w0 * w1 + v0 @ v1
    v = w0 * v1 - w1 * v0 - np.cross(v0, v1)
    return float(2 * np.arctan2(np.linalg.norm(v), abs(w)))


def displacement_speeds(movable, previous, elapsed):
    """Speeds from the pose change over the last `elapsed` seconds of simulation.

    PhysX keeps reporting a body's last velocity after it falls asleep (a resting block
    read 0.21 rad/s while its pose did not change over 50 steps), so the reported
    velocity is used only when no earlier pose is available.
    """
    speeds = {}
    for label, obj in movable.items():
        if previous is None or not elapsed or elapsed <= 0 or label not in previous:
            speeds[label] = (
                float(np.linalg.norm(as_numpy(obj.get_linear_velocity()))),
                float(np.linalg.norm(as_numpy(obj.get_angular_velocity()))),
            )
            continue
        p0, q0 = previous[label]
        p1, q1 = (np.asarray(as_numpy(x), float).ravel() for x in obj.get_world_pose())
        speeds[label] = (
            float(np.linalg.norm(p1 - np.asarray(p0, float)) / elapsed),
            rotation_angle(np.asarray(q0, float), q1) / elapsed,
        )
    return speeds


def warmup_render_assets(env, timeout=60.0):
    """Wait for texture/material loading without advancing physics.

    A dispatched RGB frame can still contain placeholder materials. Keep a
    minimum render warmup plus a quiet window after native loading completes.
    """
    import time

    import omni.usd
    from isaacsim.core.simulation_manager import SimulationManager

    start = time.monotonic()
    quiet = 0
    passes = 0
    while time.monotonic() - start < timeout:
        env.render()
        passes += 1
        stage_pending = omni.usd.get_context().get_stage_loading_status()[2]
        loading = SimulationManager.assets_loading() or stage_pending > 0
        quiet = 0 if loading else quiet + 1
        if passes >= 32 and quiet >= 8:
            return {"render_passes": passes, "assets_loading": False}
    raise TimeoutError("RoboDojo rendering assets did not finish loading")


class RoboDojoAdapter(PlatformAdapter):
    name = "robodojo"
    capabilities = Capabilities(
        replayable=False,
        object_gt="approx",
        has_expert=False,
        arms=["left", "right"],
        cameras=CAMERAS,
    )

    def __init__(self, *, app=None, env=None, control_mode="joint"):
        if control_mode not in CONTROL_MODES:
            raise ValueError(f"control_mode must be one of {CONTROL_MODES}")
        self.control_mode = control_mode
        self.app = app
        self.env = env
        self._owns_app = False
        self._entry = None
        self._obs = None
        self._t = 0
        self._native_checks = []
        self._environment_key = None
        self._owns_env = env is None
        self.capabilities = type(self).capabilities.model_copy(deep=True)
        self._main_camera = "cam_head"
        # ee mode only. None: the ee pose goes to the native IK, which picks the best of its
        # random seeds with no regard to the current joints, so an arm can swing to another
        # configuration (or spin the wrist a full turn) between two nearby targets. A number:
        # the IK runs here, the solution closest to the last joint target is taken, and an arm
        # whose closest solution still moves some joint more than this (rad) in one control
        # step holds its joints instead (ik_blocked() says why).
        self.ik_guard_rad: float | None = None
        self._joint_target: dict[str, np.ndarray] = {}
        self._ik_blocked: dict[str, str] = {}

    def reset(self, entry: SuiteEntry, seed: int) -> dict[str, Any]:
        if entry.platform != self.name:
            raise ValueError(f"Expected platform {self.name!r}")
        if not entry.task.isidentifier():
            raise ValueError("Task must be a native RoboDojo module/class name")
        kwargs = deepcopy(entry.task_kwargs)
        layout_set = kwargs.pop("layout_set", 0)
        for name, value in (("layout_set", layout_set), ("seed", seed)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if entry.success_predicate is not None and entry.success_predicate not in PREDICATES:
            raise ValueError(f"Unknown success predicate: {entry.success_predicate}")
        environment_key = (entry.task, int(layout_set), kwargs)
        if not self._owns_env and (
            self.env.task_name != entry.task
            or (self._environment_key is not None and self._environment_key != environment_key)
            or (self._environment_key is None and (kwargs or self.env.eval_seed != layout_set))
        ):
            raise ValueError("Injected environment must match the requested task/configuration")
        self._entry = None
        self._obs = None
        self._native_checks = []
        self._joint_target, self._ik_blocked = {}, {}
        self._finish_requirements = None
        if self.app is None and self.env is None:
            from env.camera_manager.capture.render_sync import zero_delay_kit_args
            from isaaclab.app import AppLauncher

            self.app = AppLauncher(
                headless=True, enable_cameras=True, device="cuda:0", kit_args=zero_delay_kit_args()
            ).app
            self._owns_app = True
        if (
            self.env is None
            or self._environment_key != environment_key
            or (self._owns_env and getattr(self.env, "rebuild_on_reset", False))
        ):
            from src.eval_client.eval_env import create_eval_env
            from task.RoboDojo.task_registry import load_task_class

            register(entry.task)
            _, task_class = load_task_class(entry.task)
            validate_task_kwargs(task_class, kwargs)
            cfg = build_config(entry.task, int(layout_set))
            if self._owns_env:
                self._close_env()
                self.env = create_eval_env(cfg, self.app, model_client=ExternalActions(), **kwargs)
                if hasattr(self.env, "configure_evaluation"):
                    self.env.configure_evaluation()
            self._environment_key = deepcopy(environment_key)
        if self.env.num_envs != 1 or self.env.task_name != entry.task:
            raise ValueError(f"Expected one {entry.task!r} environment")
        # seed is an index in the native SeedManager's sorted layout list.
        self.env.reset(seed=[int(seed)])
        self.env.run_reward()
        from utils.transformer import safe_deepcopy_keep_callable

        rm = self.env.reward_manager
        self._native_checks = safe_deepcopy_keep_callable(rm.check_list[0])
        self.env.reward_manager.step()
        self._t = 0
        self._last_poses = self._last_elapsed = None
        self._restored = {}
        self.capabilities.cameras = list(self.env.camera_manager.camera_names[0])
        if not self.capabilities.cameras:
            raise RuntimeError("Native environment has no cameras")
        self._main_camera = (
            "cam_head" if "cam_head" in self.capabilities.cameras else self.capabilities.cameras[0]
        )
        # Detect missing/unsupported labeled objects at reset, not halfway through evaluation.
        native_object_poses(self.env.scene_manager.layout_manager)
        self.render_warmup = warmup_render_assets(self.env)
        # Tasks whose native settle is not deterministic (PhysX particles on CPU)
        # end every reset on their layout state; see _pour_chain.pin_reset_state.
        if hasattr(self.env, "pin_reset_state"):
            self.env.pin_reset_state()
        self._entry = entry
        try:
            if not hasattr(self.env, "pin_reset_state"):
                self._settle_reset()
            return self._observe()
        except Exception:
            self._entry = None
            self._obs = None
            raise

    def _require_reset(self):
        if self._entry is None:
            raise RuntimeError("Call reset(entry, seed) first")

    @staticmethod
    def native_action(action: np.ndarray) -> dict[str, list[float]]:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (14,) or not np.isfinite(action).all():
            raise ValueError("Expected 14 finite absolute joint/opening targets")
        if np.any((action[[6, 13]] < 0) | (action[[6, 13]] > 1)):
            raise ValueError("Gripper opening must be in [0, 1]")
        return {
            "left_arm_joint_state": action[:6].tolist(),
            "left_ee_joint_state": action[6:7].tolist(),
            "right_arm_joint_state": action[7:13].tolist(),
            "right_ee_joint_state": action[13:14].tolist(),
        }

    @staticmethod
    def native_ee_action(action: np.ndarray) -> dict[str, list[float]]:
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError("Expected 16 finite absolute ee pose/opening targets")
        if np.any((action[[7, 15]] < 0) | (action[[7, 15]] > 1)):
            raise ValueError("Gripper opening must be in [0, 1]")
        return {
            "left_ee_pose": action[0:7].tolist(),
            "left_ee_joint_state": action[7:8].tolist(),
            "right_ee_pose": action[8:15].tolist(),
            "right_ee_joint_state": action[15:16].tolist(),
        }

    def step(self, action: np.ndarray) -> dict[str, Any]:
        self._require_reset()
        if self.env.end_flag[0]:
            raise RuntimeError("Episode ended; reset before stepping again")
        self._restored = {}  # physics advances; snapshot reads are live again
        self._last_poses = movable_poses(self.env)
        started = self._sim_time()
        if self.control_mode == "joint":
            native = self.native_action(action)
        elif self.ik_guard_rad is not None:
            native = self.guarded_ee_action(action)
        else:
            native = self.native_ee_action(action)
        self.env.take_action(native)
        self._last_elapsed = self._sim_time() - started
        self._t += 1
        return self._observe()

    def guarded_ee_action(self, action: np.ndarray) -> dict[str, list[float]]:
        """ee targets -> joint targets that stay continuous with the last ones (ik_guard_rad)."""
        ee = self.native_ee_action(action)
        rm = self.env.robot_manager
        native, self._ik_blocked = {}, {}
        for arm in ("left", "right"):
            robot = rm.get_robot_by_arm_name(f"{arm}_arm")
            ref = self._joint_target.get(arm)
            if ref is None:
                ref = np.asarray(rm.get_joint(robot)[0], dtype=np.float64)
            for _ in range(IK_ATTEMPTS):
                joints, reason = choose_continuous(
                    self._ik_solutions(robot, ee[f"{arm}_ee_pose"]), ref, self.ik_guard_rad
                )
                if joints is not None:
                    break
            if joints is None:
                joints = ref
                # Like the native IK, a pose it cannot solve just holds the arm for this step;
                # only a jump the arm could make is reported (the harness stops the move).
                if reason != "unreachable":
                    self._ik_blocked[arm] = reason
            self._joint_target[arm] = joints
            native[f"{arm}_arm_joint_state"] = joints.tolist()
            native[f"{arm}_ee_joint_state"] = ee[f"{arm}_ee_joint_state"]
        return native

    def finish_requirements(self) -> frozenset[str]:
        """What the active entry's success check requires of the robot itself at the end.

        "arms_home": both end effectors back at their reset poses (native
        all_robot_back_to_origin: each axis within 0.15 m, rotation within 20 deg);
        "grippers_open": both grippers open. Found by running the success check once and
        recording which native checks it evaluates, so it follows each task's own rubric. A
        custom rubric that evaluates the gripper check but does not report grippers_open
        (cover_blocks_rebind drops it) does not require it.
        """
        self._require_reset()
        if self._finish_requirements is not None:
            return self._finish_requirements
        rm = self.env.reward_manager
        evaluated: set[str] = set()
        native_call = rm.call_func_parser
        own = "call_func_parser" in vars(rm)

        def record(func, env_idx):
            if isinstance(func, (tuple, list)) and func and func[0] in FINISH_CHECKS:
                evaluated.add(FINISH_CHECKS[func[0]])
            return native_call(func, env_idx)

        rm.call_func_parser = record
        try:
            rubric = (self.check_success(self._entry) or {}).get("rubric") or {}
        finally:
            if own:
                rm.call_func_parser = native_call
            else:
                del rm.call_func_parser
        named = [k for k in rubric if not k.startswith(("native:", "check:"))]
        if "native_success" in rubric:
            # Wrappers that fold in the native reward (spatial, composition) read it from the
            # reward manager without evaluating the native checks again: look at their list.
            evaluated |= _finish_checks_in(
                [getattr(rm, "check_list", [[]])[0], getattr(rm, "final_check_list", [[]])[0]]
            )
        if named and "grippers_open" not in rubric:
            evaluated.discard("grippers_open")
        self._finish_requirements = frozenset(evaluated)
        return self._finish_requirements

    # Reward-manager state a success check under success_without_finish may change.
    _REWARD_STATE = (
        "check_list",
        "final_check_list",
        "score_achieved",
        "score_completed_count",
        "score_meta",
        "final_score_achieved",
        "final_score_completed_count",
        "final_score_meta",
    )

    def success_without_finish(self) -> bool:
        """Whether the success check passes now with the FINISH_CHECKS counted as passed.

        A secondary metric: the task done but the arms not back at their reset poses (or the
        grippers not open) still counts. The native checks are what decide it: every native
        evaluator call named in FINISH_CHECKS returns a pass, the native check groups still
        waiting are evaluated in order as RoboDojo's own step does, then the entry's usual
        check_success runs. The reward manager's state is restored afterwards.
        """
        from utils.transformer import safe_deepcopy_keep_callable

        self._require_reset()
        rm = self.env.reward_manager
        saved = {k: safe_deepcopy_keep_callable(getattr(rm, k)) for k in self._REWARD_STATE}
        env_success = bool(self.env.success[0])  # a tensor element would alias
        native_call = rm.call_func_parser
        own = "call_func_parser" in vars(rm)

        def finish_passes(func, env_idx):
            if isinstance(func, (tuple, list)) and func and func[0] in FINISH_CHECKS:
                return 1.0
            return native_call(func, env_idx)

        rm.call_func_parser = finish_passes
        try:
            pending = rm.check_list[0]
            while (
                pending
                and rm.func_parser._check_env_success(0)
                and all(rm.check_once(check, 0) for check in pending[0])
            ):
                pending.pop(0)
            return bool((self.check_success(self._entry) or {}).get("success"))
        finally:
            if own:
                rm.call_func_parser = native_call
            else:
                del rm.call_func_parser
            for k, v in saved.items():
                setattr(rm, k, v)
            self.env.success[0] = env_success

    def ik_blocked(self) -> dict[str, str]:
        """Arms the last guarded step held instead of jumping: arm -> wrist_limit or flip."""
        return dict(self._ik_blocked)

    def _ik_solutions(self, robot, pose) -> list[np.ndarray]:
        """Every successful native IK solution for an ee pose, in active-joint order.

        Runs the native solve_ik (same frames and seeding) but has cuRobo return all its
        seeds instead of only the lowest-cost one.
        """
        rm = self.env.robot_manager
        planner = rm.ik_solver[robot.robot_name]
        solver = planner.ik_solver
        native_solve = solver.solve_pose
        captured = {}

        def solve_all(*args, **kwargs):
            kwargs["return_seeds"] = IK_CANDIDATES
            captured["result"] = result = native_solve(*args, **kwargs)
            return result

        own = "solve_pose" in vars(solver)
        solver.solve_pose = solve_all
        try:
            first = rm.solve_ik(target_pose=list(pose), env_idx=0, robot=robot)
        finally:
            if own:
                solver.solve_pose = native_solve
            else:
                del solver.solve_pose  # back to the class method
        result = captured.get("result")
        if first.get("status") != "Success" or result is None:
            return []
        positions = np.asarray(result.js_solution.position.detach().cpu(), dtype=np.float64)
        positions = positions.reshape(-1, positions.shape[-1])
        success = np.asarray(result.success.detach().cpu()).reshape(-1)
        names = list(getattr(result.js_solution, "joint_names", None) or [])
        try:
            index = [names.index(n) for n in planner.active_joints_name]
        except ValueError:
            return [np.asarray(first["joint_value"], dtype=np.float64)]
        solutions = [positions[i, index] for i in range(len(positions)) if success[i]]
        return solutions or [np.asarray(first["joint_value"], dtype=np.float64)]

    def _observe(self):
        self.env.obs_manager.render_for_capture()
        native = self.env.obs_manager.get_obs(env_idx_list=[0])[0]
        # Policy inputs contain sensors only; object ground truth stays privileged.
        self._obs = deepcopy(
            {key: native[key] for key in ("vision", "state", "instruction", "additional_info")}
        )
        if self._entry.instruction is not None:
            self._obs["instruction"] = self._entry.instruction
        for name in self.capabilities.cameras:
            rgb = self._obs["vision"][name]["color"]
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise RuntimeError(f"Invalid native RGB buffer: {name}")
        return deepcopy(self._obs)

    def noop_action(self) -> np.ndarray:
        self._require_reset()
        result = []
        rm = self.env.robot_manager
        for arm in self.capabilities.arms:
            robot = rm.get_robot_by_arm_name(f"{arm}_arm")
            if self.control_mode == "joint":
                result.extend(rm.get_joint(robot)[0])
            else:  # the same pose the observation reports as `<arm>_ee_pose`
                result.extend(np.asarray(rm.get_real_endpose(robot)[0], dtype=np.float64))
            opening = float(rm.get_end_effector_real_val(robot)[0][0])
            lo, hi = robot.gripper_scale
            normalized = (opening - lo) / (hi - lo)
            if robot.gripper_move["sign"] != 1:
                normalized = 1 - normalized
            result.append(float(np.clip(normalized, 0, 1)))
        return np.asarray(result, dtype=np.float64)

    def frame(self) -> np.ndarray:
        self._require_reset()
        return self._obs["vision"][self._main_camera]["color"].copy()

    def privileged_state(self) -> PrivilegedState:
        self._require_reset()
        from transforms3d.quaternions import quat2mat

        rm = self.env.robot_manager
        ee_pose, gripper = {}, {}
        measured = self.noop_action()
        width = len(measured) // len(self.capabilities.arms)  # 7 joint, 8 ee; gripper last
        for i, arm in enumerate(self.capabilities.arms):
            robot = rm.get_robot_by_arm_name(f"{arm}_arm")
            pose = np.asarray(rm.get_real_endpose(robot, is_relative=False)[0]).copy()
            pose[:3] += quat2mat(pose[3:]) @ np.array([TCP_OFFSET_LINK6_X_M, 0, 0])
            ee_pose[arm] = pose
            gripper[arm] = float(measured[(i + 1) * width - 1])
        cm = self.env.camera_manager
        cameras = {}
        for i, name in enumerate(cm.camera_names[0]):
            height, width = self._obs["vision"][name]["color"].shape[:2]
            T = cm.get_camera_extrinsics(i, 0) @ np.diag([1, -1, -1, 1])
            cameras[name] = CameraModel(
                name=name,
                width=width,
                height=height,
                K=cm.get_camera_intrinsics(i, 0).tolist(),
                T_world_cam=T.tolist(),
            )
        objects, object_types = native_object_poses(self.env.scene_manager.layout_manager)
        extras = {"object_pose_source": "simulator", "object_types": object_types}
        if hasattr(self.env, "get_task_success"):
            extras["task_success"] = deepcopy(self.env.get_task_success())
        return PrivilegedState(
            t=self._t,
            ee_pose=ee_pose,
            gripper=gripper,
            cameras=cameras,
            object_pose=objects,
            extras=extras,
        )

    def check_success(self, entry: SuiteEntry) -> dict[str, Any]:
        self._require_reset()
        if entry != self._entry:
            raise ValueError("Success entry must match the active reset entry")
        if entry.success_predicate is not None:
            success = PREDICATES[entry.success_predicate](self.privileged_state(), entry)
            return {"success": bool(success), "rubric": {}}
        if hasattr(self.env, "get_task_success"):
            return deepcopy(self.env.get_task_success())
        from utils.transformer import safe_deepcopy_keep_callable

        rm = self.env.reward_manager
        success = bool(rm.get_reward()[0] > 1 - 1e-3)
        rubric = {}
        for group_id, group in enumerate(self._native_checks):
            for i, check in enumerate(group):
                # Native check_once handles nested AND/OR conditions and thresholds.
                rubric[f"check:{group_id}:{i}"] = bool(
                    rm.check_once(safe_deepcopy_keep_callable(check), 0)
                )
        return {"success": success, "rubric": rubric}

    # A reset ends at rest: physics-only steps (robots hold their reset targets) until every
    # movable object is well under check_task's 0.02 m/s / 0.2 rad/s, at most this long.
    RESET_SETTLE_SECONDS, RESET_SETTLE_WINDOW, RESET_REST = 3.0, 1, (0.005, 0.05)

    def _settle_reset(self):
        from .snapshot import refresh_cameras_after_state_change

        self.reset_settle_steps = 0
        if not movable_poses(self.env):
            return  # nothing in the scene can move
        window = self.RESET_SETTLE_WINDOW
        limit, stepped = int(self.RESET_SETTLE_SECONDS / self.env.dt), 0
        while stepped < limit:
            before = movable_poses(self.env)
            for _ in range(window):
                self.env.sim_step(render=False)
            stepped += window
            objects = native_reset_objects(self.env, previous=before, elapsed=window * self.env.dt)
            if all(
                o.linear_speed <= self.RESET_REST[0] and o.angular_speed <= self.RESET_REST[1]
                for o in objects.values()
            ):
                break
        # A resting object can keep a slow free spin that no torque stops; only objects
        # still above the rest speeds after settling are brought to rest.
        moving = {
            label
            for label, o in objects.items()
            if o.linear_speed > self.RESET_REST[0] or o.angular_speed > self.RESET_REST[1]
        }
        lm = self.env.scene_manager.layout_manager
        if moving:
            import torch
        for record in lm.get_layout_records(0, "Rigid"):
            if record.get("label") in moving:
                obj = lm.get_scene_object(0, record["inst_name"])
                obj.set_linear_velocity(torch.zeros(3))
                obj.set_angular_velocity(torch.zeros(3))
        if moving:
            self.env.sim.scene.write_data_to_sim()
            self.env.sim.sim.forward()
        self.reset_settle_steps = stepped
        refresh_cameras_after_state_change(self)

    def _sim_time(self):
        return float(self.env.sim.sim.current_time)

    def reset_objects(self):
        self._require_reset()
        # Speeds over the last control step, measured from pose change.
        return native_reset_objects(
            self.env,
            previous=getattr(self, "_last_poses", None),
            elapsed=getattr(self, "_last_elapsed", None),
        )

    def get_state(self):
        self._require_reset()
        from .snapshot import capture

        return capture(self)

    def set_state(self, state):
        self._require_reset()
        from .snapshot import restore

        restore(self, state)

    def _close_env(self):
        if self.env is not None:
            try:
                if self.env.sim is not None:
                    self.env.sim.sim._disable_app_control_on_stop_handle = True
                    self.env.close()
                else:
                    # The reset failed before the simulation existed, so the managers that
                    # env.close() tears down were never initialized; only reset the stage.
                    from env.environment.base_env import BaseEnv

                    BaseEnv.close(self.env)
            finally:  # never keep a half-closed environment for the next reset
                self.env = None
                self._environment_key = None
        self._environment_key = None

    @property
    def close_ends_process(self) -> bool:
        """Closing our own Isaac app exits the process with status 0 (fast shutdown)."""
        return self._owns_app and self.app is not None

    def close(self):
        self._close_env()
        self._entry = None
        self._obs = None
        self._native_checks = []
        if self._owns_app and self.app is not None:
            self.app.close()
            self.app = None
