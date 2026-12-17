"""RoboCasa365 single-arm mobile manipulation adapter."""

from copy import deepcopy

import numpy as np
from robocasa.utils import object_utils as OU
from robocasa.utils.env_utils import create_env
from robosuite import macros
from robosuite.environments.base import REGISTERED_ENVS
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix
from robosuite.utils.mjcf_utils import IMAGE_CONVENTION_MAPPING
from robosuite.utils.transform_utils import mat2quat

from platforms._robosuite import kitchen_reset_objects, normalize_policy_quaternions
from xsteer.platform import Capabilities, PlatformAdapter, PrivilegedState
from xsteer.schema.annotation import CameraModel

from . import tasks  # noqa: F401  (register benchmark tasks)
from .predicates import PREDICATES
from .tasks.common import SettledReset
from .wording import novel_instruction, standard_instruction

CENTER = "robot0_agentview_center"
SIZE = 256


def native_iterate_entry(entry) -> bool:
    """An Iterate native N entry: an official task under its plain native id, without tags."""
    return (
        entry is not None
        and entry.entry_id == f"robocasa365-native-{entry.task}"
        and not entry.factor_tags
    )


class RoboCasa365Adapter(PlatformAdapter):
    name = "robocasa365"
    capabilities = Capabilities(
        object_gt="gt",
        # tasks/__init__.py registers a scripted solver for every entry
        has_expert=True,
        arms=["main"],
        cameras=[CENTER, "robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand"],
    )
    env = None
    _step_success = False
    episode_instruction: str | None = None

    def is_official_task(self, entry):
        task = REGISTERED_ENVS[entry.task]
        return task.__name__ == entry.task and task.__module__.startswith("robocasa.environments.")

    def reset(self, entry, seed):
        self.entry = entry
        if self.env is not None:
            self.env.close()
            self.env = None
        if "iterate:changed" in entry.factor_tags:
            from .tasks import adaptation  # noqa: F401 (register changed tasks)
        if "calibration:kitchen" in entry.factor_tags:
            from .tasks import kitchen_calibration  # noqa: F401 (register pilot tasks)
        if "stage1:ep" in entry.factor_tags:
            from .tasks import ep_stage1  # noqa: F401
        kwargs = dict(entry.task_kwargs)
        if "stage1:ep" in entry.factor_tags and entry.entry_id == "RC-P2" and seed % 2:
            kwargs["layout_block"] = [16, -1.16, -3.55]
        if "stage1:ep" in entry.factor_tags and entry.entry_id == "RC-E3" and seed == 0:
            kwargs["support_height"] = 0.025
        planning = bool({"dev:planning-v2", "dev:planning-v3"}.intersection(entry.factor_tags))
        if planning:
            from .planning_v2 import condition_settings

            if "dev:planning-v3" in entry.factor_tags:
                from . import planning_v3  # noqa: F401
            elif entry.entry_id == "RC-P-Lid":
                from . import planning_v2_lid  # noqa: F401
            if entry.task == "DevPlanningShelfExtract":
                from . import planning_extract_shelf  # noqa: F401
            kwargs.update(condition_settings(entry, seed, kwargs))
        execution = bool({"dev:execution-v2", "dev:execution-v3"}.intersection(entry.factor_tags))
        if execution:
            if "dev:execution-v3" in entry.factor_tags:
                from .execution_v3 import conditions, reset_execution
            else:
                from .execution_v2 import conditions, reset_execution

            settings = conditions(entry, seed, kwargs)
            if entry.entry_id == "RC-E3":
                kwargs["support_height"] = settings["value"]
        if native_iterate_entry(entry):
            # Iterate's native N entries (iterate track of suites/robocasa365/v1.0.json): the
            # registered kitchen, checked against the preregistered origin before the first
            # model call.
            from contextlib import nullcontext

            from .native_gate import verify_origin
            from .native_layout import reset_layout, seeded_kitchen_build

            assert self.is_official_task(entry) and entry.success_predicate is None
            layout_seed = kwargs.pop("native_layout_seed", None)
            with seeded_kitchen_build(seed) if layout_seed is not None else nullcontext():
                self.env = create_env(
                    entry.task,
                    seed=seed,
                    camera_names=self.capabilities.cameras,
                    camera_heights=SIZE,
                    camera_widths=SIZE,
                    **kwargs,
                )
                self._step_success = False
                self.seed = seed
                self.task_parameters = dict(kwargs, native_layout_seed=layout_seed)
                obs = (
                    self.env.reset() if layout_seed is None else reset_layout(self.env, layout_seed)
                )
            self.task_parameters["native_identity"] = verify_origin(
                self, entry, seed, layout_seed, obs
            )
        else:
            self.env = create_env(
                entry.task,
                seed=0 if planning or (execution and entry.entry_id == "RC-E-Slot") else seed,
                camera_names=self.capabilities.cameras,
                camera_heights=SIZE,
                camera_widths=SIZE,
                **kwargs,
            )
            self._step_success = False
            self.seed = seed
            self.task_parameters = kwargs
            if planning:
                obs = self.env.reset()
            elif execution:
                self.task_parameters.update(settings)
                obs = reset_execution(self, entry, settings)
            elif self.uses_final_success:
                from .ep_initial import reset_stage

                obs = reset_stage(self, entry, seed)
            else:
                obs = self.env.reset()
        self.disturbance = None
        self._nd_initial_object_z = None
        if entry.task == entry.base_task and entry.task in {
            "CoffeeSetupMug",
            "PickPlaceCounterToCabinet",
        }:
            self._nd_initial_object_z = float(
                self.env.sim.data.body_xpos[self.env.obj_body_id["obj"], 2]
            )
        if "iterate:D" in entry.factor_tags:
            from .nd_disturbance_v2 import TAG, DisturbanceV2
            from .nd_events import Disturbance

            disturbance = DisturbanceV2 if TAG in entry.factor_tags else Disturbance
            if "disturbance:rc-drawer-release-v3" in entry.factor_tags:
                from .nd_drawer_release import DrawerReleaseDisturbance

                disturbance = DrawerReleaseDisturbance
            if "disturbance:rc-drawer-release-v3.1" in entry.factor_tags:
                from .nd_drawer_release import OneWayDrawerDisturbance

                disturbance = OneWayDrawerDisturbance
            self.disturbance = disturbance(self.env, entry.base_task)
        # Per-episode sentences more specific than the entry's (see wording.py): Composition
        # names this seed's cabinet and drawer by where they are; Novel entries are official
        # tasks whose sentence names the sampled instance ("cutting the eggplant skin"), which
        # the suite's seed-independent paraphrase lost.
        self.episode_instruction = None
        if callable(getattr(self.env, "episode_instruction", None)):
            self.episode_instruction = self.env.episode_instruction()
        elif getattr(entry.split, "value", entry.split) == "novel":
            sentence = self.env.get_ep_meta().get("lang") or entry.instruction
            self.episode_instruction = novel_instruction(entry.base_task, sentence)
        elif not entry.instruction:
            # Official tasks without a suite sentence (standard track).
            sentence = self.env.get_ep_meta().get("lang") or ""
            if sentence:
                self.episode_instruction = standard_instruction(
                    entry.task, sentence, self.env.get_obj_lang()
                )
        return self._policy_obs(obs)

    def step(self, action):
        advance = self.disturbance.step if self.disturbance else self.env.step
        obs, reward, _, _ = advance(action)
        self._step_success = bool(reward)
        return self._policy_obs(obs)

    def _policy_obs(self, obs):
        # Kitchen also returns object poses; only expose robot sensors and RGB.
        orientation = -IMAGE_CONVENTION_MAPPING[macros.IMAGE_CONVENTION]
        camera_keys = {f"{camera}_image" for camera in self.capabilities.cameras}
        result = {
            key: value[::orientation].copy() if key in camera_keys else value
            for key, value in obs.items()
            if key.startswith("robot0_")
        }
        normalize_policy_quaternions(result, self.env._observables)
        # Native tasks have no entry instruction; the policy reads the episode's own one.
        result["instruction"] = self.env.get_ep_meta().get("lang")
        if self.uses_final_success and self.entry.entry_id == "RC-P2":
            result["instruction"] = (
                "Carry the straw to the dining counter and place it in the glass."
            )
        dev = {"dev:execution-v2", "dev:execution-v3", "dev:planning-v2", "dev:planning-v3"}
        if dev.intersection(self.entry.factor_tags):
            result["instruction"] = self.entry.instruction
        return result

    def noop_action(self):
        # Zero delta pose/base motion and zero increment to the Panda finger command.
        return np.zeros(self.env.action_dim)

    def reset_objects(self):
        model = self.env.sim.model
        supports = ("xsteer_platform",) if "xsteer_platform" in model.geom_names else ()
        return kitchen_reset_objects(self.env, workspace_geoms=supports)

    @property
    def success_window_steps(self):
        return getattr(self.env, "success_window_steps", 0)

    def frame(self):
        return self.env.sim.render(width=SIZE, height=SIZE, camera_name=CENTER)[::-1].copy()

    def privileged_state(self):
        env = self.env
        sim = env.sim
        site = env.robots[0].eef_site_id["right"]
        xyzw = mat2quat(sim.data.site_xmat[site].reshape(3, 3))
        tcp = np.r_[sim.data.site_xpos[site], xyzw[[3, 0, 1, 2]]]
        fingers = env.robots[0].gripper["right"].joints
        gap = sum(abs(sim.data.get_joint_qpos(joint)) for joint in fingers)
        extras = {
            "sequence_events": list(env.monitor.events) if hasattr(env, "monitor") else [],
            "grasped": [name for name in env.objects if OU.check_obj_grasped(env, name)],
        }
        # Kitchen's sparse reward is already evaluated by env.step().
        extras["environment_success"] = (
            env._check_success() if isinstance(env, SettledReset) else self._step_success
        )
        if hasattr(env, "cab"):
            extras["in_cabinet"] = [
                name for name in env.objects if OU.obj_inside_of(env, name, env.cab)
            ]
        return PrivilegedState(
            t=env.timestep,
            ee_pose={"main": tcp},
            gripper={"main": float(np.clip(gap / 0.08, 0, 1))},
            cameras={
                name: CameraModel(
                    name=name,
                    width=SIZE,
                    height=SIZE,
                    K=get_camera_intrinsic_matrix(sim, name, SIZE, SIZE),
                    T_world_cam=get_camera_extrinsic_matrix(sim, name),
                )
                for name in self.capabilities.cameras
            },
            object_pose={
                name: np.r_[sim.data.body_xpos[idx], sim.data.body_xquat[idx]]
                for name, idx in env.obj_body_id.items()
            },
            extras=extras,
        )

    @property
    def uses_final_success(self):
        if native_iterate_entry(getattr(self, "entry", None)):
            return True
        return bool(
            {
                "stage1:ep",
                "dev:execution-v2",
                "dev:execution-v3",
                "dev:planning-v2",
                "dev:planning-v3",
            }.intersection(getattr(getattr(self, "entry", None), "factor_tags", ()))
        )

    def finish_evaluation(self, entry, steps, first):
        env = self.env
        success = self.check_success(entry)["success"]
        if success and first is None:
            first = steps
        if native_iterate_entry(entry):
            return dict(
                success=success,
                final_success=success,
                ever_success=first is not None,
                first_success_step=first,
                eval_version="robocasa-nd-round3-v1",
                terminal_validation_ticks=0,
            )
        ticks = round(0.5 / env.model_timestep)
        placeholder = self.noop_action()
        interval = max(1, round(env.control_timestep / env.model_timestep))
        tail = []
        for tick in range(1, ticks + 1):
            env.sim.forward()
            env._pre_action(placeholder, policy_step=False)
            env.sim.step()
            if tick % interval == 0 or tick == ticks:
                env.sim.forward()
                env.update_state()
                passed = self.check_success(entry)["success"]
                tail.append(passed)
                if observer := getattr(self, "execution_validation_observer", None):
                    observer()
                if passed and first is None:
                    first = steps
        final = all(tail[-max(1, round(0.20 / env.control_timestep)) :])
        return dict(
            success=final,
            ever_success=first is not None,
            first_success_step=first,
            final_success=final,
            terminal_validation_ticks=ticks,
            rubric=dict(
                ever_success=first is not None,
                final_success=final,
                terminal_validation_ticks=ticks,
                first_success_step=first,
            ),
        )

    def check_success(self, entry):
        if entry.success_predicate is None:
            success = self.env._check_success()
        else:
            success = PREDICATES[entry.success_predicate](self.privileged_state(), entry)
        rubric = {}
        if self.disturbance is not None:
            rubric["perturbation_trigger_step"] = self.disturbance.trigger_step
            if hasattr(self.disturbance, "audit"):
                rubric.update(self.disturbance.audit(), native_success=bool(success))
        return {"success": bool(success), "rubric": rubric}

    def recovery_metrics(self):
        from .source_metrics import recovery_metrics

        return recovery_metrics(self)

    def recovery_start_metrics(self):
        from .history_state import public_scalars

        return public_scalars(self.recovery_metrics())

    def get_state(self):
        if getattr(self.disturbance, "snapshot", None) is not None:
            from .disturbance_checkpoint import capture

            return capture(self)
        physical = self.env.sim.get_state().flatten()
        if self.uses_final_success:
            import mujoco

            sim = self.env.sim
            mask = mujoco.mjtState.mjSTATE_INTEGRATION
            integration = np.empty(mujoco.mj_stateSize(sim.model._model, mask))
            mujoco.mj_getState(sim.model._model, sim.data._data, integration, mask)
            robot = self.env.robots[0]
            goals = {
                part: {
                    k: deepcopy(v)
                    for k, v in vars(controller).items()
                    if k.startswith("goal_") or k == "_goal_update_mode"
                }
                for part, controller in robot.part_controllers.items()
            }
            execution_state = {}
            if "dev:execution-v3" in self.entry.factor_tags:
                event_fields = (
                    "pan_was_lifted",
                    "_robot_touched_food",
                    "food_touched",
                    "food_pushed",
                    "prev_food",
                )
                execution_state = dict(
                    execution_events={
                        k: deepcopy(getattr(self.env, k))
                        for k in event_fields
                        if hasattr(self.env, k)
                    },
                    execution_qacc=sim.data.qacc.copy(),
                )
            return dict(
                **execution_state,
                physical=physical,
                integration=integration,
                goals=goals,
                gripper=robot.gripper["right"].current_action.copy(),
                task=type(self.env).__name__,
                entry=self.entry.entry_id,
                seed=self.seed,
                parameters=deepcopy(self.task_parameters),
                layout=int(self.env.layout_id),
                style=int(self.env.style_id),
                timestep=self.env.timestep,
                cur_time=self.env.cur_time,
            )
        if hasattr(self.env, "get_task_history"):
            return {
                "physical": physical,
                "task_history": self.env.get_task_history(),
                "task": type(self.env).__name__,
            }
        return physical

    def state_for_comparison(self, state):
        if isinstance(state, dict) and "integration" in state:
            # The fixture comparator checks physics shared across counterfactuals.
            return state["integration"]
        if not isinstance(state, dict) or "monitor" not in state.get("task_history", {}):
            return state
        history = state["task_history"]
        # The receiving variant reinterprets the recorded events in its own order.
        monitor = {key: value for key, value in history["monitor"].items() if key != "failed"}
        return {**state, "task_history": {**history, "monitor": monitor}}

    def set_state(self, state):
        if isinstance(state, dict) and "disturbance" in state:
            from .disturbance_checkpoint import restore

            restore(self, state)
            return
        snapshot = state if isinstance(state, dict) else None
        if snapshot and snapshot["task"] != type(self.env).__name__:
            raise ValueError("Cannot restore history from a different task environment")
        if snapshot and "integration" in snapshot:
            if (snapshot["entry"], snapshot["seed"]) != (self.entry.entry_id, self.seed):
                raise ValueError("Reset the matching Stage 1 instance before restoring")
            if {
                "dev:execution-v2",
                "dev:execution-v3",
                "dev:planning-v2",
                "dev:planning-v3",
            }.intersection(self.entry.factor_tags) and snapshot[
                "parameters"
            ] != self.task_parameters:
                raise ValueError(
                    "Reset the matching execution parameter and layout before restoring"
                )
            import mujoco

            sim = self.env.sim
            mujoco.mj_setState(
                sim.model._model,
                sim.data._data,
                snapshot["integration"],
                mujoco.mjtState.mjSTATE_INTEGRATION,
            )
            sim.forward()
            robot = self.env.robots[0]
            for part, values in snapshot["goals"].items():
                for key, value in values.items():
                    setattr(robot.part_controllers[part], key, deepcopy(value))
            robot.gripper["right"].current_action = snapshot["gripper"].copy()
            self.env.timestep, self.env.cur_time = snapshot["timestep"], snapshot["cur_time"]
            self.env.update_state()
            for key, value in snapshot.get("execution_events", {}).items():
                setattr(self.env, key, deepcopy(value))
            # The wheeled controller sets its next OSC goal before refreshing the
            # arm's reference frame. Rebuild that frame at the restored base pose.
            robot.composite_controller.update_state()
            for controller in robot.part_controllers.values():
                if hasattr(controller, "new_update"):
                    controller.new_update = True
            if "execution_qacc" in snapshot:
                # Forward kinematics refreshed the derived geometry above. Restore
                # solver warm-start and accelerometer readout at the branch boundary.
                mujoco.mj_setState(
                    sim.model._model,
                    sim.data._data,
                    snapshot["integration"],
                    mujoco.mjtState.mjSTATE_INTEGRATION,
                )
                sim.data.qacc[:] = snapshot["execution_qacc"]
            self._step_success = bool(self.env._check_success())
            return
        self.env.sim.set_state_from_flattened(snapshot["physical"] if snapshot else state)
        self.env.sim.forward()
        self._step_success = False

        if hasattr(self.env, "set_task_history"):
            if snapshot:
                self.env.set_task_history(snapshot["task_history"])
            else:
                # Physical state alone is not evidence of a temporal task's completion.
                self.env.reset_task_history()
                if hasattr(self.env, "monitor"):
                    self.env.monitor.baseline = self.env.active_events()
