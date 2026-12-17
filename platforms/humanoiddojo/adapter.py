"""HumanoidDojo Main adapter: Unitree G1 + Dex3 hands, GEAR-SONIC whole-body control.

One entry builds its mother task (``task_kwargs["task"]``, a public Main id such as H02) from
the official seeded spatial reset (``SpatialRandomizer``, upstream config) and the official
100-tick SONIC standing settle, exactly as ``portable/evaluation`` does. Actions are the
dataset's 78-D vectors (SONIC token64 + 14 Dex3 hand joint targets) at 50 Hz; the policy
observation is the 640x480 ego camera plus the dataset's 46-D ``observation.state``.

Standard entries are scored by the official ``OutcomeMonitor`` (terminal rules v1, observed
every 2 ms physics step); variant entries by ``tasks/monitor.py`` on the official receptacle
geoms. ``XSTEER_DOJO_RENDERER`` picks the renderer: ``isaac`` (official Isaac Sim 5.1
PathTracing, default for evaluation) or ``mujoco`` (EGL, used by check_task review images).
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any

import numpy as np

from xsteer.platform import Capabilities, PlatformAdapter, PrivilegedState, ResetObject
from xsteer.schema.annotation import CameraModel

from .predicates import PREDICATES
from .scenes import OFFICIAL, SCENES
from .sim import DojoSim
from .tasks.monitor import Monitor
from .wuji import TASKS as WUJI_TASKS
from .wuji import WujiSim

CAMERA = "ego_view"
REST_SPEED = (0.02, 0.2)
EXTRA_SETTLE = 250  # control steps (5 s) at most


class HumanoidDojoAdapter(PlatformAdapter):
    name = "humanoiddojo"
    capabilities = Capabilities(
        object_gt="gt",
        has_expert=False,
        arms=["left", "right"],
        cameras=[CAMERA],
    )
    success_window_steps = 0

    def __init__(self) -> None:
        self._main = DojoSim(renderer=os.environ.get("XSTEER_DOJO_RENDERER"))
        self._wuji: WujiSim | None = None
        self.sim = self._main
        self.monitor: Monitor | None = None
        self.entry = None
        self.seed = None
        self._cache: dict[tuple[str, int], tuple[dict, dict, dict]] = {}
        self.official_tasks = {f"hd_{t.lower()}" for t in OFFICIAL}
        self.replayed_demo = None

    # ------------------------------------------------------------------ entries
    def _scene(self, entry):
        return SCENES.get(entry.task_kwargs.get("group", ""))

    def condition(self, entry):
        return self._scene(entry).conditions[entry.task_kwargs["condition"]]

    def is_official_task(self, entry) -> bool:
        scene = self._scene(entry)
        return entry.task in self.official_tasks or (
            scene is not None and scene.split == "standard"
        )

    # ------------------------------------------------------------------ episode
    def _select(self, task: str) -> None:
        from . import runtime
        from .wuji import wuji_paths

        if task in WUJI_TASKS:
            runtime.activate("wuji", wuji_paths())
        else:
            runtime.activate("main", runtime.main_paths())
        if task in WUJI_TASKS:
            if self._wuji is None:
                self._wuji = WujiSim()
            sim = self._wuji
        else:
            sim = self._main
        if sim is not self.sim:
            self.sim = sim
            self.monitor = None

    def reset(self, entry, seed):
        task = entry.task_kwargs["task"]
        self._select(task)
        self.entry, self.seed = entry, int(seed)
        scene = self._scene(entry)
        # Variant scenes score objects the official task leaves untouched (fruit in a bowl,
        # parts in a tray); they keep holding until those are at rest (official entries use
        # the official reset unchanged).
        rest = scene.scored_objects() if scene is not None else ()
        key = (task, int(seed), rest)
        if key not in self._cache:
            base = (task, int(seed), ())
            if base in self._cache and rest:
                self._restore(task, *self._cache[base][:2])
            else:
                self.sim.reset(task, seed=int(seed))
                self.monitor = Monitor(self.sim, None)
            speeds = self._object_speeds()
            if rest:
                for i in range(EXTRA_SETTLE):
                    if i % 10 == 9 and all(
                        speeds[n][0] <= REST_SPEED[0] / 2 and speeds[n][1] <= REST_SPEED[1] / 2
                        for n in rest
                        if n in speeds
                    ):
                        break
                    if i % 10 < 5:  # damp rocking objects, then let them settle undamped
                        self._damp(rest)
                    self.sim.step(self.sim.hold_action)
                    speeds = self._object_speeds()
                self.sim.t = 0
                self.sim.physics_step = 0
            self._cache[key] = (self.sim.layout, self.sim.get_state(), speeds)
        layout, settled, speeds = self._cache[key]
        self._restore(task, layout, settled)
        self._settle_speeds = speeds
        self.monitor.scene = scene
        self.monitor.steps = scene.all_steps() if scene else []
        self.monitor.reset()
        self.replayed_demo = None
        return self._obs()

    def _damp(self, names) -> None:
        m, d = self.sim.env.model, self.sim.env.data
        geo = Monitor(self.sim, None).geo if self.monitor is None else self.monitor.geo
        for n in names:
            try:
                j = geo.free_joint(n)
            except (KeyError, ValueError):
                continue
            d.qvel[m.jnt_dofadr[j] : m.jnt_dofadr[j] + 6] = 0

    def _restore(self, task, layout, settled):
        if self.sim.public_task != task or self.sim.env is None:
            self.sim.reset(task, state=layout)
            self.monitor = None
        self.sim.set_state(settled)
        self.sim.layout = layout
        if self.monitor is None or self.monitor.sim.env is not self.sim.env:
            self.monitor = Monitor(self.sim, None)

    def _object_speeds(self) -> dict:
        """Speeds of every free body right after the official settle (before any snapshot)."""
        geo = Monitor(self.sim, None).geo
        out = {}
        for b in range(geo.m.nbody):
            name = geo.m.body(b).name
            j = int(geo.m.body_jntadr[b])
            if j < 0 or geo.m.jnt_type[j] != 0 or name.startswith("g1_") or not name:
                continue
            out[name] = geo.speed(name)
        return out

    def advance(self, action) -> None:
        """One control step without building the policy observation (solvers, replays)."""
        self.sim.step(action)
        self.monitor.update()

    def step(self, action):
        self.advance(action)
        return self._obs()

    def noop_action(self):
        return self.sim.hold_action.copy()

    def _obs(self) -> dict[str, Any]:
        entry = self.entry
        if entry.task_kwargs.get("condition"):
            text = self.condition(entry).instruction
        else:
            text = entry.instruction
        return {
            f"{CAMERA}_rgb": self.frame(),
            "observation.state": self.sim.state(),
            "instruction": text,
        }

    def frame(self):
        return self.sim.frame()

    # ------------------------------------------------------------------ scoring
    def check_success(self, entry):
        if entry.success_predicate is not None:
            ok = PREDICATES[entry.success_predicate](self.privileged_state(), entry)
            return {"success": bool(ok), "rubric": {}}
        if entry.task in self.official_tasks:
            return {
                "success": self.sim.native_success,
                "rubric": {"native_outcome": self.sim.native_success},
            }
        rubric = self.monitor.rubric(self.condition(entry))
        return {"success": all(rubric.values()), "rubric": rubric}

    # ------------------------------------------------------------------ state
    def get_state(self):
        return {"sim": self.sim.get_state(), "monitor": self.monitor.get()}

    def set_state(self, state):
        self.sim.set_state(state["sim"])
        self.monitor.set(deepcopy(state["monitor"]))

    # ------------------------------------------------------------------ reset checks
    def _scored(self, entry) -> tuple[str, ...]:
        scene = self._scene(entry)
        if scene is not None:
            return scene.scored_objects()
        names = []
        geo = self.monitor.geo
        for n in OFFICIAL[entry.task_kwargs["task"]].objects:
            try:
                geo.free_joint(n)
                names.append(n)
            except (KeyError, ValueError):
                continue
        return tuple(names)

    def reset_objects(self):
        geo = self.monitor.geo
        out = {}
        for name in self._scored(self.entry):
            touching = geo.contacts_of(name) - geo.robot_bodies
            lin, ang = self._settle_speeds.get(name, geo.speed(name))
            out[name] = ResetObject(supported=bool(touching), linear_speed=lin, angular_speed=ang)
        return out

    def reset_issues(self):
        issues = []
        if self.sim.fallen():
            issues.append("the robot has fallen after the settle")
        geo = self.monitor.geo
        for name in self._scored(self.entry):
            if geo.touched_by_robot(name):
                issues.append(f"the robot touches {name} after reset")
        return issues

    # ------------------------------------------------------------------ ground truth
    def privileged_state(self) -> PrivilegedState:
        import mujoco as mj

        m, d = self.sim.env.model, self.sim.env.data
        ee, grip = {}, {}
        for arm, site in (("left", "left_wrist_yaw_link"), ("right", "right_wrist_yaw_link")):
            b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "g1_" + site)
            if b >= 0:
                ee[arm] = np.r_[d.xpos[b], d.xquat[b]]
        hands = self.sim.adapter.hand_targets
        half = len(hands) // 2
        grip["left"] = float(1 - np.clip(np.mean(np.abs(hands[:half])) / 1.5, 0, 1))
        grip["right"] = float(1 - np.clip(np.mean(np.abs(hands[half:])) / 1.5, 0, 1))
        objects = {}
        for name in self._scored(self.entry) if self.entry else ():
            b = self.monitor.geo.body(name)
            objects[name] = np.r_[d.xpos[b], d.xquat[b]]
        return PrivilegedState(
            t=self.sim.t,
            ee_pose=ee,
            gripper=grip,
            cameras=self._cameras(),
            object_pose=objects,
            extras={
                "events": dict(self.monitor.first),
                "native_status": self.sim.native_status,
                "native_success_at": self.sim.native_success_at,
            },
        )

    def _cameras(self) -> dict[str, CameraModel]:
        import mujoco as mj

        m, d = self.sim.env.model, self.sim.env.data
        mj.mj_forward(m, d)
        h, w = 480, 640
        T = np.eye(4)
        if isinstance(self.sim, WujiSim):
            eye, forward, up, fovy = self.sim.camera()
            z = np.asarray(forward, float) / np.linalg.norm(forward)
            x = np.cross(z, up)
            x /= np.linalg.norm(x)
            T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
            T[:3, 3] = eye
        else:
            cid = int(self.sim.env.camera_id)
            fovy = m.cam_fovy[cid]
            T[:3, :3] = d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            T[:3, 3] = d.cam_xpos[cid]
        fy = h / (2 * np.tan(np.radians(fovy) / 2))
        K = np.array([[fy, 0, w / 2], [0, fy, h / 2], [0, 0, 1.0]])
        return {CAMERA: CameraModel(name=CAMERA, width=w, height=h, K=K, T_world_cam=T)}

    def close(self):
        self._main.close()
        if self._wuji is not None:
            self._wuji.close()
