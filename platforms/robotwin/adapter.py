"""RoboTwin adapter, with lazy imports and a process-local development planner."""

from __future__ import annotations

import json
import math
import os
import random
import sys
from contextlib import contextmanager
from copy import deepcopy
from importlib import import_module
from pathlib import Path

import numpy as np

from xsteer.platform import (
    Capabilities,
    PlatformAdapter,
    PrivilegedState,
    ResetObject,
    workspace_supported,
)
from xsteer.schema.annotation import CameraModel

from .execution_layout import LATENT_FIELDS, execution_layout
from .upstream import verify_upstream

CAMERA_CALIBRATION_KEYS = {"intrinsic_cv", "extrinsic_cv", "cam2world_gl"}
MAX_RESET_ATTEMPTS = 32
# Upstream clean tasks with their step limit and full instruction (Iterate's native N entries).
NATIVE_CATALOG = json.loads((Path(__file__).parent / "tasks/standard.json").read_text())
ITERATE_NATIVE_TAG = "eval:robotwin-native-final-v1"
ITERATE_NATIVE_VERSION = "robotwin-native-final-v1"


class RoboTwinAdapter(PlatformAdapter):
    name = "robotwin"
    capabilities = Capabilities(
        object_gt="gt",
        has_expert=True,
        arms=["left", "right"],
        cameras=["head_camera"],
    )

    def __init__(self, upstream=None):
        root = upstream or os.environ.get("ROBOTWIN_ROOT")
        if not root:
            raise ValueError("Set ROBOTWIN_ROOT to the pinned RoboTwin checkout")
        self.upstream = Path(root).resolve()
        self.env = None
        self.entry = None
        self._classes = None

    @contextmanager
    def runtime(self):
        previous = Path.cwd()
        try:
            os.chdir(self.upstream)
            yield
        finally:
            os.chdir(previous)

    def is_official_task(self, entry):
        """Iterate's native N entries build the raw upstream class; standard-track entries wrap it
        in tasks/native.py, so they are not official in this sense."""
        return (
            entry is not None
            and ITERATE_NATIVE_TAG in getattr(entry, "factor_tags", ())
            and entry.task in NATIVE_CATALOG
            and entry.task == entry.base_task
        )

    def reset(self, entry, seed):
        import yaml

        if self._classes is None:
            verify_upstream(self.upstream)
            sys.path.insert(0, str(self.upstream))
            from .tasks.planner import install

            with self.runtime():
                install()
                from .tasks.composition import TASK_CLASSES as COMPOSITION_CLASSES
                from .tasks.motion import TASK_CLASSES as MOTION_CLASSES
                from .tasks.motion_arm import TASK_CLASSES as ARM_CLASSES
                from .tasks.motion_drawer import TASK_CLASSES as DRAWER_CLASSES
                from .tasks.motion_grasp import TASK_CLASSES as GRASP_CLASSES
                from .tasks.motion_hammer import TASK_CLASSES as HAMMER_CLASSES
                from .tasks.motion_tray import TASK_CLASSES as TRAY_CLASSES
                from .tasks.motion_wall import TASK_CLASSES as WALL_CLASSES
                from .tasks.rebind import TASK_CLASSES as REBIND_CLASSES
                from .tasks.semantic import TASK_CLASSES as SEMANTIC_CLASSES
                from .tasks.spatial import TASK_CLASSES as SPATIAL_CLASSES

                TASK_CLASSES = {
                    **COMPOSITION_CLASSES,
                    **SEMANTIC_CLASSES,
                    **SPATIAL_CLASSES,
                    **REBIND_CLASSES,
                    **MOTION_CLASSES,
                    **GRASP_CLASSES,
                    **DRAWER_CLASSES,
                    **ARM_CLASSES,
                    **HAMMER_CLASSES,
                    **TRAY_CLASSES,
                    **WALL_CLASSES,
                }
            self._classes = TASK_CLASSES
        self.close()
        # Iterate's single-condition tasks (tasks/iterate) and its native N entries come first.
        from .tasks.iterate import REVISED_E_TAG, REVISED_E_VERSION, physical_hook
        from .tasks.iterate import task_class as iterate_class

        iterate_native = ITERATE_NATIVE_TAG in entry.factor_tags
        with self.runtime():
            single_class = iterate_class(entry)
        task_class = single_class or self._classes.get(entry.task)
        if task_class is None and iterate_native:
            with self.runtime():
                task_class = getattr(import_module(f"envs.{entry.task}"), entry.task)
        if task_class is None and entry.split == "standard":
            # an unmodified upstream task (a standard-track mother task, tasks/native.py)
            from .tasks.native import native_class

            with self.runtime():
                module = import_module(f"envs.{entry.task}")
            self._classes[entry.task] = task_class = native_class(getattr(module, entry.task))
        if task_class is None:
            raise ValueError(f"Unregistered task {entry.task}")
        task_kwargs = dict(entry.task_kwargs)
        layout_seed = (
            task_kwargs.pop("layout_seed", None)
            if entry.task in LATENT_FIELDS or iterate_native
            else None
        )
        step_budget = task_kwargs.pop("step_budget", None)
        if step_budget is not None and (type(step_budget) is not int or step_budget < 1):
            raise ValueError("RoboTwin step_budget must be a positive integer")
        scene = task_kwargs.pop("scene_config", "clean")
        if scene not in {"clean", "randomized"}:
            raise ValueError(f"Unknown RoboTwin scene configuration: {scene}")
        config = yaml.safe_load(
            (self.upstream / f"env_cfg/task_config/demo_{scene}.yml").read_text()
        )
        embodiment = self.upstream / "assets/embodiments/aloha-agilex"
        robot_config = yaml.safe_load((embodiment / "config.yml").read_text())
        config.update(
            task_name=entry.base_task,
            need_plan=False,
            save_data=False,
            render_freq=0,
            left_robot_file=str(embodiment),
            right_robot_file=str(embodiment),
            left_embodiment_config=deepcopy(robot_config),
            right_embodiment_config=deepcopy(robot_config),
            dual_arm_embodied=True,
            eval_mode=True,
        )
        self.config = deepcopy(config)
        self.entry, self.seed = entry, seed
        # a native task's instruction is per episode (upstream's templates filled from the
        # expert run, see _upstream_instruction); None: the entry's own
        self.native_instruction = None
        # Eval seeds of a frozen suite are expert-checked here, as in RoboTwin's own evaluation:
        # a scene the reference solver cannot solve is replaced by the next derived scene seed.
        expert_check = entry.eval_seeds is not None and seed in entry.eval_seeds
        scene_seed, layout = seed, 0
        for attempt in range(MAX_RESET_ATTEMPTS):
            if expert_check and not self._expert_solves(
                entry, task_class, scene_seed, config, task_kwargs, step_budget
            ):
                layout += 1
                scene_seed = int(np.random.SeedSequence([seed, layout]).generate_state(1)[0])
                continue
            with self.runtime():
                self.scene_seed = scene_seed
                random.seed(scene_seed)
                self.env = task_class()
                if REVISED_E_TAG in entry.factor_tags:
                    self.env.success_eval_version = REVISED_E_VERSION
                if scene == "randomized" and attempt:
                    # Upstream can reject a falling distractor before the first action.
                    # Keep the task seed, camera, table, and task actors identical.
                    clutter = self.env.get_cluttered_table

                    def resample_clutter(clutter=clutter, attempt=attempt):
                        nuisance_seed = int(
                            np.random.SeedSequence([seed, attempt, 7919]).generate_state(1)[0]
                        )
                        np.random.seed(nuisance_seed)
                        random.seed(nuisance_seed)
                        return clutter()

                    self.env.get_cluttered_table = resample_clutter
                try:
                    from envs.utils.create_actor import UnStableError
                except ImportError:  # upstream without the clutter check
                    UnStableError = ()

                try:
                    with execution_layout(self.env, layout_seed):
                        self.env.setup_demo(seed=scene_seed, **deepcopy(config), **task_kwargs)
                except UnStableError as exc:
                    if scene != "randomized" or attempt + 1 == MAX_RESET_ATTEMPTS:
                        raise
                    print(f"{entry.entry_id} seed {seed}: retry clutter draw {attempt + 1}: {exc}")
                    self.close()
                    continue
                if iterate_native:
                    self.env.report_final_success = True
                    self.env.success_eval_version = ITERATE_NATIVE_VERSION
                    self.env.success_hold_ticks = math.ceil(1.0 / self.env.scene.get_timestep())
                if step_budget is not None:
                    self.env.step_lim = step_budget
                if iterate_native and single_class is None:
                    self.env.set_instruction(
                        entry.instruction or NATIVE_CATALOG[entry.task]["instruction"]
                    )
                    return self._policy_obs()
                self.env.set_instruction(self.native_instruction or entry.instruction)
                if single_class is not None:
                    self._iterate_hook, self._pulse = physical_hook(self.env, entry)
                    self._iterate_hook.__enter__()
                    return self._policy_obs()
                # A matched pair must accept the same layout under either condition.
                if not self.check_success(entry)["success"] and not any(
                    self.env.evidence.result(condition)["success"]
                    for condition in getattr(self.env, "conditions", ())
                    if condition != self.env.condition
                ):
                    return self._policy_obs()
                self.close()
            layout += 1
            scene_seed = int(np.random.SeedSequence([seed, layout]).generate_state(1)[0])
        raise RuntimeError(
            f"{entry.entry_id}: no {'expert-solvable, ' if expert_check else ''}unsolved reset "
            f"for seed {seed} after {MAX_RESET_ATTEMPTS} attempts"
        )

    def _expert_solves(self, entry, task_class, scene_seed, config, task_kwargs, step_budget):
        """Whether the registered reference solver solves the scene built from ``scene_seed``.

        RoboTwin's own evaluation keeps a seed only when its expert succeeds on it; the same
        seed can build a different scene on another machine, so the check runs where the
        evaluation runs. The scene is closed afterwards and rebuilt for the policy.
        """
        from .tasks import SOLVERS, solve

        solver = SOLVERS.get(entry.task, solve)
        with self.runtime():
            random.seed(scene_seed)
            self.env = task_class()
            self.env.setup_demo(seed=scene_seed, **deepcopy(config), **task_kwargs)
            if step_budget is not None:
                self.env.step_lim = step_budget
            self.env.set_instruction(entry.instruction)
        try:
            solver(self, entry)
            solved = bool(getattr(self.env, "plan_success", True)) and bool(
                self.env.evidence.result()["success"]
            )
            if solved and entry.instruction is None:
                self.native_instruction = self._upstream_instruction(entry, scene_seed)
        except Exception as exc:  # a failed plan is a failed expert run
            print(f"{entry.entry_id} scene seed {scene_seed}: expert failed ({exc})", flush=True)
            solved = False
        self.close()
        return solved

    def _upstream_instruction(self, entry, scene_seed):
        """A native task's instruction as RoboTwin's evaluation makes it: an "unseen" template
        of the task filled from the expert run's ``info``, chosen with the scene seed."""
        sys.path.insert(0, str(self.upstream / "description/utils"))
        try:
            from generate_episode_instructions import generate_episode_descriptions
        finally:
            sys.path.pop(0)
        with self.runtime():
            info = (self.env.info or {}).get("info", {})
            results = generate_episode_descriptions(entry.base_task, [info], 100)
        choices = results[0]["unseen"] if results else []
        if not choices:
            return None
        return str(np.random.default_rng(scene_seed).choice(choices))

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape not in ((14,), (16,)) or not np.isfinite(action).all():
            raise ValueError(
                "RoboTwin action must be 14 finite qpos values or 16 ee values "
                "(per arm gripper pose xyz + wxyz, then the gripper)"
            )
        with self.runtime():
            if action.shape == (16,):
                # Native take_action('ee'): RoboTwin's own cuRobo plans each arm's path.
                if not getattr(self.env.robot, "_xsteer_native_ee", False):
                    from envs.robot.planner import build_native_ee_planners

                    build_native_ee_planners(self.env.robot)
                self.env.take_action(action, action_type="ee")
            else:
                self.env.take_action(action, action_type="qpos")
            return self._policy_obs()

    def _policy_obs(self):
        obs = self.env.get_obs()
        cameras = {
            name: {
                key: value for key, value in fields.items() if key not in CAMERA_CALIBRATION_KEYS
            }
            for name, fields in obs["observation"].items()
        }
        instruction = getattr(self, "native_instruction", None)
        if instruction is None and self.is_official_task(self.entry):
            instruction = self.env.get_instruction()
        obs = {**obs, "observation": cameras}
        if instruction is not None:
            obs["instruction"] = instruction  # policy_eval.task_instruction
        return obs

    def take_replay_contacts(self):
        pairs = getattr(self.env, "replay_contacts", None)
        if pairs is None:
            return None
        value = "|".join(sorted(pairs))
        pairs.clear()
        return value

    def replay_object_poses(self):
        """Private physical evidence for the execution calibration recordings."""
        if self.entry is None or "calibration:physical" not in self.entry.factor_tags:
            return {}
        actors = getattr(self.env, "scene_objects", None)
        if actors is None:
            actors = {"block": self.env.box, "target": self.env.target_box}
        poses = {}
        for name, actor in actors.items():
            pose = actor.get_pose()
            poses[name] = np.r_[pose.p, pose.q]
        return poses

    def noop_action(self):
        return np.array(
            self.env.robot.get_left_arm_jointState() + self.env.robot.get_right_arm_jointState()
        )

    @property
    def success_window_steps(self):
        return 125 if self.entry and self.entry.task.startswith(("Motion_", "Demo_")) else 0

    def success_window_elapsed(self, noop_steps):
        if self.success_window_steps:
            return self.env.evidence.steps >= self.success_window_steps
        return super().success_window_elapsed(noop_steps)

    def reset_objects(self):
        from sapien.physx import PhysxArticulation, PhysxRigidDynamicComponent

        if hasattr(self.env, "objects"):
            actors = self.env.objects
        else:
            actors = {"subject": self.env.subject, "target": self.env.support()}
        table = self.env.table
        table_id = table.per_scene_id
        surfaces = {table_id}
        owners = {table_id: table_id}
        bodies = {}
        centers = {}
        for key, actor in actors.items():
            entity = actor.actor
            if isinstance(entity, PhysxArticulation):
                parts = entity.get_links()
                fixed = entity.get_root().joint.type == "fixed"
            else:
                body = entity.find_component_by_type(PhysxRigidDynamicComponent)
                parts = [] if body is None else [body]
                fixed = body is None or body.kinematic
                owners[entity.per_scene_id] = key
            for part in parts:
                owners[part.entity.per_scene_id] = key
            if fixed:
                # For example, native Rebind destinations include a floor-level bin.
                surfaces.add(key)
            else:
                bodies[key] = parts
                for part in parts:
                    centers[part.entity.per_scene_id] = (
                        part.entity.pose * part.cmass_local_pose
                    ).p[2]
        contacts = set()
        for contact in self.env.scene.get_contacts():
            for point in contact.points:
                if abs(point.normal[2]) < 0.3:
                    continue
                first, second = (body.entity.per_scene_id for body in contact.bodies)
                height = point.position[2]
                for upper, lower in ((first, second), (second, first)):
                    if (
                        upper not in centers
                        or lower not in owners
                        or owners[upper] == owners[lower]
                        or height > centers[upper] + 0.01
                    ):
                        continue
                    if lower == table_id and height < table.pose.p[2] - 0.01:
                        continue
                    if owners[lower] in surfaces or (
                        lower in centers and centers[lower] < centers[upper]
                    ):
                        contacts.add((owners[upper], owners[lower]))
        # Some Motion fixtures begin in a real, already loaded grasp. The task
        # supplies roots only after checking current bilateral finger contact.
        if hasattr(self.env, "held_reset_supports"):
            surfaces.update(self.env.held_reset_supports())
        supported = workspace_supported(contacts, surfaces)
        return {
            key: ResetObject(
                supported=key in supported,
                linear_speed=float(max(np.linalg.norm(part.linear_velocity) for part in parts)),
                angular_speed=float(max(np.linalg.norm(part.angular_velocity) for part in parts)),
            )
            for key, parts in bodies.items()
        }

    def frame(self):
        self.env._update_render()
        camera = self.camera()
        camera.take_picture()
        return (np.clip(camera.get_picture("Color")[..., :3], 0, 1) * 255).astype(np.uint8)

    def camera(self):
        return next(
            c
            for c, n in zip(
                self.env.cameras.static_camera_list,
                self.env.cameras.static_camera_name,
                strict=True,
            )
            if n == "head_camera"
        )

    def privileged_state(self):
        camera = self.camera()
        # SAPIEN model frame is OpenGL; flip Y/Z for OpenCV camera axes.
        transform = camera.get_model_matrix() @ np.diag([1, -1, -1, 1])
        if self.is_official_task(self.entry):
            return PrivilegedState(
                t=self.env.take_action_cnt,
                ee_pose={
                    arm: np.asarray(getattr(self.env.robot, f"get_{arm}_tcp_pose")())
                    for arm in ("left", "right")
                },
                gripper={
                    arm: getattr(self.env.robot, f"get_{arm}_gripper_val")()
                    for arm in ("left", "right")
                },
                cameras={
                    "head_camera": CameraModel(
                        name="head_camera",
                        width=camera.width,
                        height=camera.height,
                        K=camera.get_intrinsic_matrix().tolist(),
                        T_world_cam=transform.tolist(),
                    )
                },
                extras={"native_success": self.check_success(self.entry)["success"]},
            )
        paired = hasattr(self.env, "objects")
        objects = (
            self.env.objects
            if paired
            else {self.env.subject.get_name(): self.env.subject, "target": self.env.support()}
        )
        return PrivilegedState(
            t=self.env.evidence.steps,
            ee_pose={
                a: np.array(getattr(self.env.robot, "get_" + a + "_tcp_pose")())
                for a in ("left", "right")
            },
            gripper={
                a: float(getattr(self.env.robot, "get_" + a + "_gripper_val")())
                for a in ("left", "right")
            },
            cameras={
                "head_camera": CameraModel(
                    name="head_camera",
                    width=camera.width,
                    height=camera.height,
                    K=camera.get_intrinsic_matrix().tolist(),
                    T_world_cam=transform.tolist(),
                )
            },
            object_pose={
                key: np.r_[obj.get_pose().p, obj.get_pose().q] for key, obj in objects.items()
            },
            extras={
                **(
                    {"motion_result": self.env.evidence.result()}
                    if self.entry.task.startswith("Motion_")
                    else {}
                ),
                **(
                    {"demo_result": self.env.evidence.result()}
                    if self.entry.task.startswith("Demo_")
                    else {}
                ),
                "paired_result" if paired else "semantic_result": self.env.evidence.result(),
                "events": deepcopy(self.env.evidence.events),
                **(
                    {
                        "paired_results": {
                            c: self.env.evidence.result(c) for c in self.env.conditions
                        }
                    }
                    if paired
                    else {}
                ),
            },
        )

    @property
    def uses_final_success(self):
        return bool(getattr(self.env, "report_final_success", False))

    def finish_evaluation(self, entry, steps, first):
        """Validate using the live drives, without a policy action, IK or a new target."""
        env = self.env
        ticks = getattr(env, "success_hold_ticks", 0)
        if first is None and env.check_success():
            first = steps
        with self.runtime():
            for _ in range(ticks):
                env.scene.step()  # installed task hook samples the rubric once per physics tick
                if first is None and env.check_success():
                    first = steps
        result = self.check_success(entry)
        return {
            **result,
            "first_success_step": first,
            "ever_success": first is not None,
            "final_success": result["success"],
            "terminal_validation_ticks": ticks,
            "eval_version": getattr(env, "success_eval_version", "robotwin-e-success-v2"),
        }

    def check_success(self, entry):
        if self.entry.entry_id != entry.entry_id:
            raise ValueError("entry does not match reset task")
        if getattr(self, "_iterate_hook", None) is not None:
            success = bool(
                self.env.check_success()
                if self.uses_final_success
                else self.env.eval_success or self.env.check_success()
            )
            rubric = self.env.rubric() if "iterate:changed" in entry.factor_tags else {}
            if self._pulse:
                rubric["perturbation_trigger_tick"] = self._pulse.trigger
                rubric["perturbation_applied_ticks"] = self._pulse.applied
            return {"success": success, "rubric": rubric}
        if self.is_official_task(entry):
            return {
                "success": bool(self.env.eval_success or self.env.check_success()),
                "rubric": {},
            }
        if entry.success_predicate:
            from .predicates import PREDICATES

            return {
                "success": bool(
                    PREDICATES[entry.success_predicate](self.privileged_state(), entry)
                ),
                "rubric": {},
            }
        return self.env.evidence.result()

    def get_state(self):
        if self.is_official_task(self.entry) or (
            getattr(self, "_iterate_hook", None) is not None and not hasattr(self.env, "evidence")
        ):
            raise NotImplementedError("Use validated native-action replay for this RoboTwin task")
        evidence = deepcopy(
            {k: v for k, v in vars(self.env.evidence).items() if k not in ("env", "fingers")}
        )
        if hasattr(self.env, "basket_contacts"):
            # PhysX packs poses and velocities, but leaves out contact pairs.
            evidence["restored_contacts"] = self.env.basket_contacts()
        return {
            "task": self.entry.task,
            "seed": self.seed,
            "physics": deepcopy(self.env.scene.physx_system.pack()),
            "evidence": evidence,
            "drives": [
                [j.get_drive_target().copy(), j.get_drive_velocity_target().copy()]
                for j in self.env.robot.left_entity.get_active_joints()
            ],
            "execution": {
                key: deepcopy(getattr(self.env, key))
                for key in ("take_action_cnt", "eval_success", "plan_success", "stage_success_tag")
                if hasattr(self.env, key)
            },
            "numpy_rng": deepcopy(np.random.get_state()),
            "python_rng": random.getstate(),
            "robot_grippers": [self.env.robot.left_gripper_val, self.env.robot.right_gripper_val],
            **(
                {
                    "composition_native_state": [
                        {
                            key: deepcopy(vars(component)[key])
                            for key in ("origin_z", "stage_success_tag")
                            if key in vars(component)
                        }
                        for component in self.env.components
                    ]
                }
                if self.entry.task.startswith("Composition_")
                else {}
            ),
        }

    def set_state(self, state):
        if self.is_official_task(self.entry) or (
            getattr(self, "_iterate_hook", None) is not None and not hasattr(self.env, "evidence")
        ):
            raise NotImplementedError("Use validated native-action replay for this RoboTwin task")
        if (state["task"], state["seed"]) != (self.entry.task, self.seed):
            raise ValueError("RoboTwin snapshots require the same task and seed")
        self.env.scene.physx_system.unpack(deepcopy(state["physics"]))
        if "composition_native_state" in state:
            for component, native in zip(
                self.env.components, state["composition_native_state"], strict=True
            ):
                for key, value in native.items():
                    setattr(component, key, deepcopy(value))
        # Tool events can first appear during a rollout. Restoring an earlier
        # snapshot must remove those later latches, not only overwrite old keys.
        for key in tuple(vars(self.env.evidence)):
            if key not in ("env", "fingers") and key not in state["evidence"]:
                delattr(self.env.evidence, key)
        self.env.evidence.restored_contacts = None
        for k, v in state["evidence"].items():
            setattr(self.env.evidence, k, deepcopy(v))
        self.env.robot.left_gripper_val, self.env.robot.right_gripper_val = state["robot_grippers"]
        for joint, (position, velocity) in zip(
            self.env.robot.left_entity.get_active_joints(), state["drives"], strict=True
        ):
            joint.set_drive_target(position)
            joint.set_drive_velocity_target(velocity)
        for key, value in state["execution"].items():
            setattr(self.env, key, deepcopy(value))
        np.random.set_state(deepcopy(state["numpy_rng"]))
        random.setstate(state["python_rng"])

    def close(self):
        if getattr(self, "_iterate_hook", None) is not None:
            self._iterate_hook.__exit__(None, None, None)
            self._iterate_hook = None
        if self.env is not None:
            self.env.close_env()
            self.env = None
            # The task's wrapped scene.step closure makes a reference cycle, so the old scene
            # (and its GPU buffers, about 0.75 GB per episode) is freed only by a full
            # collection, which Python rarely runs on its own in a long multi-episode process.
            import gc

            gc.collect()
