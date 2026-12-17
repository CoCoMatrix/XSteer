"""GR1 absolute joint-position control with annotation-aligned observations."""

import random
from copy import deepcopy

import numpy as np

from platforms._robosuite import kitchen_reset_objects, normalize_policy_quaternions
from xsteer.platform import Capabilities, PlatformAdapter, PrivilegedState
from xsteer.schema.annotation import CameraModel

from .sim import CAMERA, HANDS, HEIGHT, SIZE, WIDTH, camera_intrinsics, camera_pose, palm_ids, tcp
from .tasks import register_tasks
from .wording import episode_instruction

ROBOT = "GR1ArmsAndWaistFourierHands"
TRAINING_STYLE_IDS = (0, 1, 2, 3, 4, 5, 6, 7, 8, 11)
MAX_RESET_ATTEMPTS = 20
MAX_SETTLE_STEPS = 100
STABLE_SETTLE_STEPS = 10
VALIDATION_NOOPS = 10


class RoboCasaGR1Adapter(PlatformAdapter):
    name = "robocasa_gr1"
    capabilities = Capabilities(
        object_gt="gt",
        # tasks/__init__.py registers a scripted solver for every entry
        has_expert=True,
        arms=["left", "right"],
        cameras=[CAMERA],
    )

    def __init__(self):
        self.env = None
        self.renderer = None
        self.entry = None
        # Direct control reads this sentence, which states what the success check requires.
        self.episode_instruction = None

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.env is not None:
            self.env.close()
            self.env = None

    def reset(self, entry, seed):
        import robosuite
        from robocasa.utils.gym_utils.gymnasium_groot import GrootRoboCasaEnv
        from robosuite.controllers import load_composite_controller_config

        self.close()
        register_tasks()
        self.entry = entry  # PolicyIO.native_step_limit reads the entry's split and plan
        try:
            self.episode_instruction = episode_instruction(entry)
        except (KeyError, ValueError, IndexError):
            self.episode_instruction = None  # not a dev-suite task: keep the entry's sentence
        np.random.seed(seed)
        random.seed(seed)
        controller = load_composite_controller_config(controller=None, robot=ROBOT)
        controller["type"] = "BASIC"
        controller["composite_controller_specific_configs"] = {}
        controller["control_delta"] = False
        self.env = robosuite.make(
            entry.task,
            robots=ROBOT,
            controller_configs=controller,
            camera_names=[CAMERA],
            has_renderer=False,
            has_offscreen_renderer=False,
            use_camera_obs=False,
            seed=seed,
            **{
                "style_ids": list(TRAINING_STYLE_IDS),
                "obj_instance_split": "A",
                **entry.task_kwargs,
            },
        )
        self._seed = seed
        self._transform = GrootRoboCasaEnv.process_img_cotrain
        for _ in range(MAX_RESET_ATTEMPTS):
            obs, settled = self._settled_reset()
            issues = (
                self.reset_issues()
                if settled
                else [f"objects did not settle within {MAX_SETTLE_STEPS} steps"]
            )
            if not issues:
                self._instruction = entry.instruction or self.env.get_ep_meta()["lang"]
                return self._policy_obs(obs)
            if self.renderer is not None:
                self.renderer.close()
                self.renderer = None
        self.close()
        raise ValueError(f"{entry.entry_id} seed {seed}: invalid reset: {', '.join(issues)}")

    def _settled_reset(self):
        obs = self.env.reset()
        sim = self.env.sim
        sim.forward()
        self.env.update_state()
        self._bind_sim()
        self._last_action = np.zeros(self.env.action_dim)

        # Native resets can leave the coupled Fourier fingers under load.
        # Give those contacts time to settle before exposing the first observation.
        reset_history = getattr(self.env, "reset_task_history", None)
        clock = self.env.timestep, self.env.cur_time, self.env.done
        minimum_steps = 8 if hasattr(self.env, "variant") else 32
        stable_steps = 0
        candidate = None
        settled = False
        for step in range(1, MAX_SETTLE_STEPS + 1):
            obs = self._advance(self.noop_action())
            if self._moving_objects(0.015, 0.15):
                stable_steps = 0
                candidate = None
                continue
            stable_steps += 1
            if candidate is None:
                if step >= minimum_steps and stable_steps >= STABLE_SETTLE_STEPS:
                    candidate = self.get_state()
                    validation_end = step + VALIDATION_NOOPS
            elif step == validation_end:
                if not self._unsupported_distractors():
                    # Expose the state whose next no-ops we just validated.
                    self.set_state(candidate)
                    obs = self.env._get_observations(force_update=True)
                    settled = True
                break
        if reset_history:
            reset_history()
        self.env.timestep, self.env.cur_time, self.env.done = clock

        if capture_region := getattr(self.env, "capture_reset_region", None):
            capture_region()
        return obs, settled

    def _moving_objects(self, linear_limit, angular_limit):
        import mujoco

        moving = []
        velocity = np.empty(6)
        for name, body in self.env.obj_body_id.items():
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0
            )
            if (
                np.linalg.norm(velocity[3:]) > linear_limit
                or np.linalg.norm(velocity[:3]) > angular_limit
            ):
                moving.append(name)
        return moving

    def reset_issues(self) -> list[str]:
        """Report task-specific support, layout and first-frame visibility failures."""
        check = getattr(self.env, "reset_issues", None)
        issues = list(check()) if check is not None else []
        issues.extend(f"{name} is still moving" for name in self._moving_objects(0.02, 0.2))
        issues.extend(f"{name} has no counter support" for name in self._unsupported_distractors())
        from .tasks.common import has_upward_contact

        spec = getattr(self.env, "spec", {})
        names = getattr(self.env, "reset_visible_objects", ())
        if spec.get("split") == "motion":
            support = "xsteer_support" if spec["mode"] == "raised" else self.env.counter
            if not has_upward_contact(self.env, self.env.objects["obj"], support):
                issues.append("obj has no support at its Motion source")
            names = ("obj",)
        if issues:
            return issues
        if not names:
            return issues

        import mujoco

        self._update_render_scene()
        self.renderer.enable_segmentation_rendering()
        try:
            segmentation = self.renderer.render()
        finally:
            self.renderer.disable_segmentation_rendering()
        geom_ids = segmentation[:, :, 0]
        is_geom = segmentation[:, :, 1] == mujoco.mjtObj.mjOBJ_GEOM
        root_bodies = self.model.body_rootid[self.model.geom_bodyid]
        for name in names:
            root = self.env.obj_body_id[name]
            ids = np.flatnonzero(root_bodies == root)
            mask = is_geom & np.isin(geom_ids, ids)
            rgb_mask = np.repeat(mask[:, :, None], 3, axis=2).astype(np.uint8) * 255
            visible = self._transform(rgb_mask)[:, :, 0]
            if visible.sum() < 3 * 255:
                issues.append(f"{name} is obscured in the policy camera")
        return issues

    def _unsupported_distractors(self):
        from .tasks.common import has_upward_contact

        if self.entry is not None and self.entry.task.startswith("PosttrainPnPNovel"):
            # Upstream novel-object tasks rest distractors on their own containers by design;
            # only the dev tasks require every distractor to stand on the counter.
            return []
        return [
            name
            for name, obj in self.env.objects.items()
            if name.startswith("distractor_obj")
            and not has_upward_contact(self.env, obj, self.env.counter)
        ]

    def _bind_sim(self):
        self.model = self.env.sim.model._model
        self.data = self.env.sim.data._data
        self.camera_id = self.model.camera(CAMERA).id
        self.palms = palm_ids(self.model)
        self.K = camera_intrinsics(self.model, self.camera_id)
        self.model.vis.global_.offwidth = WIDTH
        self.model.vis.global_.offheight = HEIGHT

    def _policy_obs(self, obs):
        result = {name: value for name, value in obs.items() if name.startswith("robot0_")}
        self._update_base_to_eef(result)
        normalize_policy_quaternions(result, self.env._observables)
        result[f"{CAMERA}_image"] = self.frame()
        result["instruction"] = self._instruction
        return result

    def _update_base_to_eef(self, obs):
        from robosuite.utils.transform_utils import mat2quat

        robot = self.env.robots[0]
        data = self.env.sim.data
        base = robot.robot_model.base.correct_naming("center")
        base_pos = data.get_site_xpos(base)
        world_to_base = data.get_site_xmat(base).T
        # Upstream's sensor closures capture the same arm. Keep their site/body
        # conventions and evaluate each arm's transform directly.
        for side in HANDS:
            site = robot.eef_site_id[side]
            body = robot.robot_model.eef_name[side]
            fields = {
                "pos": world_to_base @ (data.site_xpos[site] - base_pos),
                "quat": mat2quat(world_to_base @ data.get_body_xmat(body)),
                "quat_site": mat2quat(world_to_base @ data.site_xmat[site].reshape(3, 3)),
            }
            for suffix, value in fields.items():
                key = f"robot0_base_to_{side}_eef_{suffix}"
                if key in obs:
                    obs[key] = value

    def noop_action(self):
        composite = self.env.robots[0].composite_controller
        action = self._last_action.copy()
        for part, controller in composite.part_controllers.items():
            if not part.endswith("_gripper") and hasattr(controller, "joint_pos"):
                lo, hi = composite._action_split_indexes[part]
                controller.update(force=True)
                action[lo:hi] = controller.joint_pos
        return action

    def reset_objects(self):
        # The raised Motion variant stands its object on a block it adds to the scene,
        # so that block counts as a workspace surface for the support chain.
        model = self.env.sim.model
        supports = ("xsteer_support",) if "xsteer_support" in model.geom_names else ()
        return kitchen_reset_objects(self.env, workspace_geoms=supports)

    def _advance(self, action):
        obs, _, _, _ = self.env.step(action)
        self._last_action = np.asarray(action).copy()
        return obs

    def step(self, action):
        return self._policy_obs(self._advance(action))

    def frame(self):
        self._update_render_scene()
        return self._transform(self.renderer.render())

    def _update_render_scene(self):
        import mujoco

        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
        option = mujoco.MjvOption()
        option.geomgroup[0] = 0
        option.sitegroup[:] = 0
        self.renderer.update_scene(self.data, camera=CAMERA, scene_option=option)

    def privileged_state(self):
        env = self.env
        sim = env.sim
        gripper = {}
        for side in HANDS:
            joints = env.robots[0].gripper[side].joints
            values = []
            for joint in joints:
                i = sim.model.joint_name2id(joint)
                lo, hi = sim.model.jnt_range[i]
                if hi > lo:
                    values.append(
                        1 - np.clip((sim.data.get_joint_qpos(joint) - lo) / (hi - lo), 0, 1)
                    )
            gripper[side] = float(np.mean(values)) if values else 0.0
        monitor = getattr(env, "monitor", None)
        return PrivilegedState(
            t=env.timestep,
            ee_pose={side: tcp(self.data, self.palms[side], side) for side in HANDS},
            gripper=gripper,
            cameras={
                CAMERA: CameraModel(
                    name=CAMERA,
                    width=SIZE,
                    height=SIZE,
                    K=self.K,
                    T_world_cam=camera_pose(self.data, self.camera_id),
                )
            },
            object_pose={
                name: np.r_[sim.data.body_xpos[i], sim.data.body_xquat[i]]
                for name, i in env.obj_body_id.items()
            },
            extras={
                "environment_success": bool(env._check_success()),
                "sequence_events": list(monitor.events) if monitor else [],
            },
        )

    def check_success(self, entry):
        predicate = entry.success_predicate
        if predicate and predicate != "environment_success":
            from .predicates import PREDICATES

            success = PREDICATES[predicate](self.privileged_state(), entry)
        else:
            success = self.env._check_success()
        monitor = getattr(self.env, "monitor", None)
        return {
            "success": bool(success),
            "rubric": {e: e in monitor.events for e in monitor.order} if monitor else {},
        }

    def get_state(self):
        import mujoco

        env = self.env
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        integration = np.empty(mujoco.mj_stateSize(self.model, spec))
        mujoco.mj_getState(self.model, self.data, integration, spec)
        return dict(
            task=type(env).__name__,
            seed=self._seed,
            physical=integration,
            history=deepcopy(env.get_task_history()) if hasattr(env, "get_task_history") else None,
            clock=(env.timestep, env.cur_time, env.done),
            last_action=self._last_action.copy(),
        )

    def state_for_comparison(self, state):
        # A counterfactual rechecks event order for its own instruction.
        comparable = dict(state)
        history = comparable["history"]
        if history is not None and history["monitor"] is not None:
            monitor = {key: value for key, value in history["monitor"].items() if key != "failed"}
            comparable["history"] = {**history, "monitor": monitor}
        return comparable

    def set_state(self, state):
        import mujoco

        env = self.env
        if state["task"] != type(env).__name__:
            raise ValueError("State belongs to a different task")
        if state["seed"] != self._seed:
            raise ValueError("State belongs to a different scene seed")
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        mujoco.mj_setState(self.model, self.data, state["physical"], spec)
        warmstart = self.data.qacc_warmstart.copy()
        env.sim.forward()
        # Forward refreshes contacts and replaces the next step's warm start.
        self.data.qacc_warmstart[:] = warmstart
        env.update_state()
        env.timestep, env.cur_time, env.done = state["clock"]
        if state["history"] is not None and (restore := getattr(env, "set_task_history", None)):
            restore(state["history"])
        self._last_action = state["last_action"].copy()
        env._get_observations(force_update=True)
