"""Single-arm LIBERO adapter in XSteer camera, action and pose conventions."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from platforms._robosuite import reset_objects
from xsteer.platform import Capabilities, PlatformAdapter, PrivilegedState
from xsteer.schema.annotation import CameraModel

from .wording import standard_instruction

SIZE = 256


class LiberoAdapter(PlatformAdapter):
    name = "libero"
    capabilities = Capabilities(
        object_gt="gt",
        has_expert=False,
        arms=["main"],
        cameras=["agentview", "robot0_eye_in_hand"],
    )

    def reset(self, entry, seed):
        from libero.libero import get_libero_path
        from libero.libero.envs.env_wrapper import ControlEnv

        from .sim import TRAIN
        from .tasks import CANDIDATES, TASK_BDDL, TASK_CONFIGURE

        self.close()
        random.seed(seed)
        np.random.seed(seed)
        if entry.task in TASK_BDDL:
            bddl = TASK_BDDL[entry.task]()
        else:
            row = TRAIN[entry.task]
            bddl = Path(get_libero_path("bddl_files")) / row["suite"] / (row["task"] + ".bddl")
        self.env = ControlEnv(
            bddl_file_name=str(bddl),
            camera_names=self.capabilities.cameras,
            camera_heights=SIZE,
            camera_widths=SIZE,
            hard_reset=False,
        )
        try:
            obs = self.env.env.reset()
            if entry.task in CANDIDATES:
                from .tasks.instruct_env import restore

                obs = restore(self.env, entry.task_kwargs["condition"], seed)
            elif entry.task in TASK_CONFIGURE:
                TASK_CONFIGURE[entry.task](self.env.env, entry.task_kwargs)
            elif entry.task not in TASK_BDDL:
                import torch

                states = torch.load(
                    Path(get_libero_path("init_states"))
                    / row["suite"]
                    / (row["task"] + ".pruned_init"),
                    weights_only=False,
                )
                obs = self.env.set_init_state(states[seed % len(states)])
            self.entry = entry
            # Native tasks (xsteer.evaluate.native_entries) carry no instruction: use the task's.
            self.native_instruction = getattr(self.env, "language_instruction", None)
            # Official tasks of the standard suite: a sentence that states what the success
            # check requires (wording.py); used by the e2e harness ahead of the entry's.
            self.episode_instruction = None
            split = getattr(entry, "split", None)
            if getattr(split, "value", split) == "standard":
                self.episode_instruction = standard_instruction(entry.task)
            return self.policy_observation(obs)
        except Exception:
            self.close()
            raise

    def policy_observation(self, obs):
        proprio = {
            key: obs[key].copy()
            for key in (
                "robot0_joint_pos",
                "robot0_gripper_qpos",
                "robot0_eef_pos",
                "robot0_eef_quat",
            )
        }
        proprio["robot0_eef_quat"] = proprio["robot0_eef_quat"][[3, 0, 1, 2]]
        return {
            # Suite sentence, else LIBERO's own language for native tasks, else the task name.
            "instruction": self.entry.instruction
            or getattr(self, "native_instruction", None)
            or self.entry.task.replace("_", " "),
            "image": obs["agentview_image"][::-1].copy(),
            "wrist_image": obs["robot0_eye_in_hand_image"][::-1].copy(),
            "proprio": proprio,
        }

    def step(self, action):
        actions = np.asarray(action, dtype=float)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions):
            raise ValueError("expected a 7D OSC action or a nonempty action chunk")
        for a in actions:
            obs, _, _, _ = self.env.step(a)
        return self.policy_observation(obs)

    def noop_action(self):
        # PandaGripper.format_action integrates the sign of the last command.
        # A zero increment preserves its current finger command.
        return np.zeros(7)

    def reset_objects(self):
        env = self.env.env
        movable = {name: env.obj_body_id[name] for name in env.objects_dict}
        fixtures = {env.obj_body_id[name] for name in env.fixtures_dict}
        # The arena builds the table, independently of the BDDL fixtures.
        arena = env.model.mujoco_arena
        for name in ("table_body", "coffee_table_body", "living_room_table_body"):
            if (table := getattr(arena, name, None)) is not None:
                fixtures.add(env.sim.model.body_name2id(table.get("name")))
        # In EmptyArena the named floor body is the task's working surface.
        if env.workspace_name == "floor":
            fixtures.add(env.sim.model.body_name2id(arena.floor_body.get("name")))
        return reset_objects(env, movable, fixtures)

    def reset_issues(self):
        env = self.env.env
        if not hasattr(env, "layout") or not hasattr(env, "bank_index"):
            return []
        diagnostics = env.layout.get("guard", {}).get("diagnostics", {})
        return [
            f"Reviewed Motion layout {env.bank_index}: {reason}"
            for reason, indices in diagnostics.items()
            if env.bank_index in indices
        ]

    def frame(self):
        return self.env.sim.render(width=SIZE, height=SIZE, camera_name="agentview")[::-1].copy()

    def privileged_state(self):
        return self._state(self.env.env, self.env.env.timestep)

    def _state(self, e, frame):
        from .sim import camera, tcp

        sim = e.sim
        model, data = sim.model._model, sim.data._data
        cameras = {}
        for name in self.capabilities.cameras:
            K, pose = camera(model, data, name, SIZE, SIZE)
            cameras[name] = CameraModel(
                name=name, width=SIZE, height=SIZE, K=K.tolist(), T_world_cam=pose.tolist()
            )
        gap = sum(abs(sim.data.get_joint_qpos(j)) for j in e.robots[0].gripper.joints)
        return PrivilegedState(
            t=frame,
            ee_pose={"main": tcp(model, data)},
            gripper={"main": float(np.clip(gap / 0.08, 0, 1))},
            cameras=cameras,
            extras={
                "native_success": bool(e._check_success()),
                **({"instruct_goals": e.truth.copy()} if hasattr(e, "truth") else {}),
            },
            object_pose={
                k: np.r_[data.xpos[i], data.xquat[i]].copy() for k, i in e.obj_body_id.items()
            },
        )

    def check_success(self, entry):
        from .predicates import PREDICATES

        if entry.success_predicate:
            ok = PREDICATES[entry.success_predicate](self.privileged_state(), entry)
        else:
            ok = self.env.check_success()
        return {"success": bool(ok), "rubric": {}}

    def get_state(self):
        state = {
            "physical": self.env.sim.get_state().flatten().copy(),
            "gripper_command": self.env.env.robots[0].gripper.current_action.copy(),
        }

        env = self.env.env
        if hasattr(env, "condition") and hasattr(env, "history"):
            state.update(
                instruct_scene=self.entry.task,
                instruct_history=env.history(),
                bank_index=env.bank_index,
                mocap_pos=env.sim.data.mocap_pos.copy(),
                mocap_quat=env.sim.data.mocap_quat.copy(),
            )
        return state

    def set_state(self, state):
        # Older snapshots contain only physics and have no command to restore.
        physical = state
        if isinstance(state, dict):
            if "instruct_scene" in state:
                if state["instruct_scene"] != self.entry.task:
                    raise ValueError("Cannot restore a snapshot into a different Instruct scene")
                self.env.sim.data.mocap_pos[:] = state["mocap_pos"]
                self.env.sim.data.mocap_quat[:] = state["mocap_quat"]
                self.env.env.restore_history(state["instruct_history"])
                self.env.env.bank_index = state["bank_index"]
            physical = state["physical"]
            self.env.env.robots[0].gripper.current_action = state["gripper_command"].copy()
        self.env.sim.set_state_from_flattened(physical)
        self.env.sim.forward()
        self.env.env._post_process()
        if hasattr(self.env.env, "history") and not (
            isinstance(state, dict) and "instruct_history" in state
        ):
            # A legacy physics-only snapshot cannot establish an ordered trajectory.
            self.env.env.first = {}
            self.env.env.clock = 0
            self.env.env.observe_goals()

    def close(self):
        if getattr(self, "env", None) is not None:
            self.env.close()
            self.env = None
