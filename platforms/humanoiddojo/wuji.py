"""HumanoidDojo five-finger (Tac) tasks S01-S04: Unitree G1 + Wuji hands, GEAR-SONIC body control.

Mirrors the upstream ``fivefinger-render-control`` control interface
(``python/control_runtime.py``): frozen initial-state slots from the ``fivefinger-cpu``
bundle, 1 kHz physics, 50 Hz control with 20 physics steps per action, actions =
SONIC token64 + 40 Wuji joint targets (20 per hand), state72 = body29 + Wuji40 + gravity.
Upstream ships no scorer for these tasks; success is scored by ``tasks/monitor.py``.

Seeds map to the 20 frozen slots (``trial = seed % 20``); S02-S04 ship one unique state
repeated across slots, S01 twelve.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from . import runtime
from .sim import _plain_state, _restore_plain

TASKS = ("S01", "S02", "S03", "S04")
SETTLE_TICKS = 100
CONTROL_HZ = 50


def bundle_dirs() -> tuple[Path, Path]:
    home = runtime.HOME / "eval_home"
    return home / "fivefinger-render-control/bundle", home / "fivefinger-cpu/bundle"


def wuji_paths() -> list[str]:
    rc, cpu = bundle_dirs()
    return [str(rc / "python"), str(cpu / "python")]


def _setup():
    runtime.activate("wuji", wuji_paths())


class WujiSim:
    """Same surface as sim.DojoSim for the adapter and tasks/monitor.py."""

    hidden = ()
    family = "wuji"

    def __init__(self):
        _setup()
        self.env = None
        self.public_task = None
        self._renderer = None
        self._frame_cache = None
        self.hooks = []
        self.native_status, self.native_success_at, self.monitor = "NOT_SCORED", None, None

    # ------------------------------------------------------------------ episode
    def reset(
        self, task: str, seed: int | None = None, state: dict | None = None, mutate=None
    ) -> None:
        import control_runtime as cr

        self.close_episode()
        trial = int(state["trial"] if state is not None else (seed or 0) % 20)
        env, adapter = cr.environment(task, trial)
        m, d = env.model, env.data
        pelvis = d.xmat[adapter.pelvis].reshape(3, 3)
        env.task = dict(
            env.task,
            robot_spawn={
                "xy": d.xpos[adapter.pelvis, :2].tolist(),
                "yaw": float(np.arctan2(pelvis[1, 0], pelvis[0, 0])),
            },
        )
        env.camera_id = -1
        self.env, self.adapter, self.public_task = env, adapter, task
        self.internal_task = cr.ALIASES[task]
        rc, _ = bundle_dirs()
        self.encoder = cr.SonicMotionEncoder(sonic_root=rc / "sonic")
        self.controller = cr.SonicPolicyBackend(m, d, adapter, sonic_root=rc / "sonic")
        self.extra_tops = {"counter": "table_surface"}  # the counter top collision box
        if mutate is not None:
            mutate(self)
        self._settle()
        self.layout = {"trial": trial}
        self.t = 0
        self.physics_step = 0

    def _surface_under(self, body: str) -> str:
        """'#<geom id>' of the collision surface straight below ``body`` (the counter top)."""
        import mujoco as mj

        m, d = self.env.model, self.env.data
        mj.mj_forward(m, d)
        b = m.body(body).id
        geomid = np.array([-1], dtype=np.int32)
        start = d.xpos[b] + np.array([0.0, 0.0, 0.3])
        down = np.array([0.0, 0.0, -1.0])
        for _ in range(50):  # skip visual-only geoms and the mug itself
            dist = mj.mj_ray(m, d, start, down, None, 1, b, geomid)
            if geomid[0] < 0:
                raise RuntimeError(f"no counter surface found under {body}")
            g = int(geomid[0])
            if (m.geom_contype[g] or m.geom_conaffinity[g]) and int(
                m.body_rootid[m.geom_bodyid[g]]
            ) != int(m.body_rootid[b]):
                break
            start = start + down * (dist + 1e-4)
        return f"#{int(geomid[0])}"

    def _settle(self):
        """check_control.py's standing hold (frozen pose token, current hand pose)."""
        import control_runtime as cr

        env, a = self.env, self.adapter
        d = env.data
        q = np.tile(d.qpos[a.qa], (10, 1))
        dq = np.zeros_like(q)
        root = slice(a.rootqa + 3, a.rootqa + 7)
        quats = np.tile(d.qpos[root], (10, 1))
        self.encoder.reset_heading(quats[0], quats[0])
        hand = d.qpos[a.hand_qa].copy()
        token = None
        for _ in range(SETTLE_TICKS):
            token, _ = self.encoder.encode_g1(q, dq, quats, d.qpos[root], playing=False)
            cr.control_step(env, a, self.controller, np.r_[token, hand])
        self.hold_action = np.r_[np.asarray(token, dtype=np.float64).reshape(64), hand].astype(
            np.float32
        )

    def step(self, action) -> None:
        import control_runtime as cr

        a = np.asarray(action, dtype=np.float64).reshape(104)
        cr.control_step(self.env, self.adapter, self.controller, a)
        self.physics_step += 20
        self.t += 1
        self._frame_cache = None
        for hook in self.hooks:
            hook(self)

    @property
    def native_success(self) -> bool:
        return False

    def fallen(self) -> bool:
        d, a = self.env.data, self.adapter
        return bool(d.xpos[a.pelvis, 2] < 0.45 or d.xmat[a.pelvis].reshape(3, 3)[2, 2] < 0.6)

    def state(self) -> np.ndarray:
        import control_runtime as cr

        return cr.state72(self.env, self.adapter)

    # ------------------------------------------------------------------ rendering
    def frame(self) -> np.ndarray:
        if self._frame_cache is None:
            self._frame_cache = self._render()
        return self._frame_cache

    def camera(self):
        """(eye, forward, up, fovy) of the training ego camera (training_camera_reference)."""
        from g1_humanoidbench_cameras import world_camera

        rc, _ = bundle_dirs()
        alias = self.internal_task
        meta = json.loads(
            (rc / "training_camera_reference" / alias / "50hz/source_manifest.json").read_text()
        )["camera_metadata"]["ego_view"]
        eye, forward, up = world_camera(
            self.env.model,
            self.env.data,
            (meta["parent_body"], meta["position_in_parent_m"], meta["forward_in_parent"]),
        )
        return eye, forward, up, meta["fovy_deg"]

    def _render(self) -> np.ndarray:
        import mujoco as mj
        from g1_humanoidbench_cameras import set_mujoco_camera

        m, d = self.env.model, self.env.data
        if self._renderer is None:
            self._renderer = mj.Renderer(m, height=480, width=640, max_geom=20000)
        opt = mj.MjvOption()
        opt.geomgroup[:] = 1
        opt.geomgroup[2] = opt.geomgroup[5] = 0
        opt.sitegroup[:] = 0
        mj.mj_forward(m, d)
        self._renderer.update_scene(d, scene_option=opt)
        eye, forward, up, fovy = self.camera()
        set_mujoco_camera(self._renderer.scene, eye, forward, up, fovy=fovy)
        scene = self._renderer.scene
        for geom in scene.geoms[: scene.ngeom]:
            if (
                geom.objtype == mj.mjtObj.mjOBJ_GEOM
                and geom.objid >= 0
                and m.geom(geom.objid).name.startswith(("hb_d405_left_", "hb_d405_right_"))
            ):
                geom.rgba[3] = 0
        return self._renderer.render().copy()

    # ------------------------------------------------------------------ state
    def get_state(self) -> dict:
        import mujoco as mj

        spec = mj.mjtState.mjSTATE_INTEGRATION
        physics = np.empty(mj.mj_stateSize(self.env.model, spec))
        mj.mj_getState(self.env.model, self.env.data, physics, spec)
        return {
            "task": self.public_task,
            "physics": physics,
            "hand_targets": np.asarray(self.adapter.hand_targets).copy(),
            "history": [{k: v.copy() for k, v in f.items()} for f in self.controller.history],
            "last_action": self.controller.last_action.copy(),
            "policy_ticks": self.controller.policy_ticks,
            "adapter": _plain_state(self.adapter),
            "hold_action": self.hold_action.copy(),
            "t": self.t,
            "physics_step": self.physics_step,
        }

    def set_state(self, state: dict) -> None:
        import mujoco as mj

        if state["task"] != self.public_task:
            raise ValueError("cannot restore a snapshot from another task")
        state = copy.deepcopy(state)
        m, d = self.env.model, self.env.data
        mj.mj_setState(m, d, state["physics"], mj.mjtState.mjSTATE_INTEGRATION)
        _restore_plain(self.adapter, state["adapter"])
        self.adapter.hand_targets[:] = state["hand_targets"]
        self.controller.history.clear()
        self.controller.history.extend(state["history"])
        self.controller.last_action[:] = state["last_action"]
        self.controller.policy_ticks = state["policy_ticks"]
        self.hold_action = state["hold_action"].copy()
        self.t, self.physics_step = state["t"], state["physics_step"]
        mj.mj_forward(m, d)
        mj.mj_setState(m, d, state["physics"], mj.mjtState.mjSTATE_INTEGRATION)
        self._frame_cache = None

    # ------------------------------------------------------------------ teardown
    def close_episode(self):
        if self._renderer is not None:
            try:
                self._renderer.close()
            except Exception:
                pass
            self._renderer = None
        if self.env is not None:
            for x in (self.controller, self.encoder):
                try:
                    x.close()
                except Exception:
                    pass
            self.env = None

    def close(self):
        self.close_episode()
