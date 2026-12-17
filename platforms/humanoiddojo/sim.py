"""In-process HumanoidDojo Main episode: MuJoCo physics + GEAR-SONIC + native outcome monitor.

This mirrors the upstream evaluation path step for step, without its policy socket:

  portable/evaluation/random_start.py   fresh seeded SpatialRandomizer reset -> state dict
  native_worker.restore / collect_trial  fresh model, SonicAdapter, restore, live visibility,
                                         camera override, 100-tick SONIC standing settle
  collect_trial scored loop              one control tick = controller.step(token64, hands14)
                                         then 10 x (apply_command, env.step) at 2 ms
  outcome_monitor.OutcomeMonitor         native terminal outcome, observed every physics step

Seeds: ``SpatialRandomizer(env, seed=seed)`` with the upstream config, so one seed gives one
validated layout (robot spawn +/-0.3 m, +/-20 deg; task objects +/-6 cm, +/-20 deg).

Rendering: ``renderer="isaac"`` uses the official Isaac Sim 5.1 PathTracing worker through the
same socket protocol as the evaluator (640x480). ``renderer="mujoco"`` uses MuJoCo's EGL
renderer on the same ego camera (fast, for debugging and CPU pods).
"""

from __future__ import annotations

import copy
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

from . import runtime

MODEL_FIELDS = (
    "body_pos",
    "body_quat",
    "geom_pos",
    "geom_quat",
    "geom_rgba",
    "geom_group",
    "geom_contype",
    "geom_conaffinity",
)
DATA_FIELDS = (
    "qpos",
    "qvel",
    "act",
    "ctrl",
    "qacc_warmstart",
    "mocap_pos",
    "mocap_quat",
    "eq_active",
)
CONTROL_HZ = 50
PHYSICS_PER_CONTROL = 10
HORIZON_S = 180.0
SETTLE_TICKS = 100


class _NullWriter:
    def write(self, _):
        return 0

    def close(self):
        pass


class IsaacServer:
    """One shared Isaac renderer process (portable/evaluation/renderer_worker.py)."""

    def __init__(self, gpu: int = 0):
        self.dir = Path(tempfile.mkdtemp(prefix="dojo-isaac-", dir=os.environ.get("TMPDIR")))
        self.socket = Path(tempfile.mkdtemp(prefix="dji-", dir="/tmp")) / "figure.sock"
        c = runtime.capture_config()
        request = dict(
            service_dir=str(runtime.SERVICE),
            batch_dir=c["batch_dir"],
            scene_bundle=str(runtime.BUNDLE),
            assets_manifest=str(runtime.WORKSPACE / "assets-manifest.json"),
            render_socket=str(self.socket),
            renderer_output=str(self.dir / "renderer"),
            gpu=gpu,
        )
        runtime_json = self.dir / "request.json"
        import json

        runtime_json.write_text(json.dumps(request))
        env = dict(
            os.environ,
            OMNI_KIT_ACCEPT_EULA="YES",
            MUJOCO_GL="disable",
            PYTHONUNBUFFERED="1",
            XDG_CACHE_HOME=str(runtime.HOME / "cache/isaac-xdg"),
        )
        for key in ("PYTHONPATH", "LD_PRELOAD", "PYOPENGL_PLATFORM"):
            env.pop(key, None)
        # Headless container images lack a few X/GL client libraries that Isaac's MDL/Iray and
        # MaterialX plugins link against (libGLU, libXt, libSM, libICE, libOpenGL);
        # env/install.sh unpacks the Ubuntu 22.04 packages under $HOME/syslibs.
        syslibs = runtime.HOME / "syslibs/root/usr/lib/x86_64-linux-gnu"
        if syslibs.is_dir():
            env["LD_LIBRARY_PATH"] = f"{syslibs}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
        self.log = (self.dir / "isaac.log").open("w")
        worker = runtime.UPSTREAM / "portable/evaluation/renderer_worker.py"
        self.proc = subprocess.Popen(
            [str(runtime.ISAAC_PYTHON), "-I", "-B", str(worker), "--request", str(runtime_json)],
            env=env,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + 900
        while not self.socket.is_socket():
            if self.proc.poll() is not None:
                raise RuntimeError(f"Isaac renderer exited; see {self.dir / 'isaac.log'}")
            if time.monotonic() > deadline:
                raise TimeoutError("Isaac renderer did not start")
            time.sleep(0.5)

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()


class DojoSim:
    """One HumanoidDojo Main task in MuJoCo, driven by 78-D SONIC-level actions at 50 Hz."""

    def __init__(self, renderer: str | None = None, gpu: int = 0):
        runtime.activate("main", runtime.main_paths())
        self.renderer_kind = renderer or os.environ.get("XSTEER_DOJO_RENDERER", "isaac")
        self.gpu = gpu
        self._isaac_server: IsaacServer | None = None
        self._observation = None  # per-episode Isaac client or MuJoCo renderer
        self.env = None
        self.public_task = None
        self._frame_cache = None
        self._tmp = Path(tempfile.mkdtemp(prefix="dojo-sim-", dir=os.environ.get("TMPDIR")))
        self.hooks = []  # callables run after every physics step (task monitors)

    # ------------------------------------------------------------------ build
    def _load(self, asset):
        from native_worker import load_environment

        return load_environment(copy.deepcopy(asset))

    def randomized_state(self, public_task: str, seed: int) -> dict:
        """random_start.generate() in memory: one validated spatial reset for ``seed``."""
        from g1_humanoidbench_bridge import SonicAdapter
        from g1_spatial_randomization import SpatialRandomizer
        from humanoidbench.layout import snapshot_model

        asset = runtime.assets()[runtime.public_to_internal()[public_task]]
        env = self._load(asset)
        try:
            env._layout_base = snapshot_model(env.model)
            adapter = SonicAdapter(env, Path(runtime.capture_config()["sonic_root"]))
            spawn = env.task.get("robot_spawn")
            spawn = (*spawn["xy"], spawn["yaw"]) if spawn else None
            # seed < 0 selects the nominal authored layout (randomizer disabled).
            receipt = SpatialRandomizer(env, seed=max(int(seed), 0), enabled=seed >= 0).reset(
                adapter=adapter, spawn=spawn
            )
            if receipt.get("status") not in ("accepted", "disabled"):
                raise RuntimeError(f"{public_task} seed {seed}: spatial reset not accepted")
            values = {"model_" + n: getattr(env.model, n).copy() for n in MODEL_FIELDS}
            values.update({"data_" + n: getattr(env.data, n).copy() for n in DATA_FIELDS})
            values.update(
                ink_erased=env.whiteboard.erased.copy(),
                magnet_previous=env.magnet.previous.copy(),
                magnet_previous_drag=env.magnet.previous_drag.copy(),
            )
            values["receipt"] = receipt
            return values
        finally:
            env.close()

    def reset(
        self, public_task: str, seed: int | None = None, state: dict | None = None, mutate=None
    ) -> None:
        """Build ``public_task`` from a seeded layout (or an explicit ``state`` dict) and settle.

        ``mutate(sim)`` runs after the layout is restored and before SONIC settling; task
        variants use it to move scene objects.
        """
        import mujoco as mj
        from camera_profile import apply_camera
        from g1_humanoidbench_bridge import SonicAdapter
        from simulation_visibility import apply_live_visibility
        from sonic_policy_backend import SonicMotionEncoder, SonicPolicyBackend

        self.close_episode()
        internal = runtime.public_to_internal()[public_task]
        asset = copy.deepcopy(runtime.assets()[internal])
        values = state if state is not None else self.randomized_state(public_task, seed)
        env = self._load(asset)
        self.env, self.public_task, self.internal_task, self.asset = (
            env,
            public_task,
            internal,
            asset,
        )
        cfg = runtime.capture_config()
        adapter = SonicAdapter(env, Path(cfg["sonic_root"]))
        # native_worker.restore with an in-memory state
        for n in MODEL_FIELDS:
            getattr(env.model, n)[:] = values["model_" + n]
        mj.mj_setConst(env.model, env.data)
        for n in DATA_FIELDS:
            getattr(env.data, n)[:] = values["data_" + n]
        env.whiteboard.reset(env.model)
        env.whiteboard.erased[:] = values["ink_erased"]
        for erased, gid in zip(env.whiteboard.erased, env.whiteboard.geoms, strict=True):
            if erased:
                env.model.geom_rgba[gid, 3] = 0
        env.magnet.previous[:] = values["magnet_previous"]
        env.magnet.previous_drag[:] = values["magnet_previous_drag"]
        env.data.time = 0.0
        adapter.hand_targets[:] = env.data.qpos[adapter.qa[29:]]
        adapter.last_command = None
        mj.mj_forward(env.model, env.data)
        self.layout = values
        self.adapter = adapter
        if mutate is not None:
            mutate(self)
            mj.mj_forward(env.model, env.data)
        self.hidden = apply_live_visibility(env.model, mj, internal)
        camera = cfg.get("camera_overrides", {}).get(internal)
        if camera:
            apply_camera(env, camera)
        self.encoder = SonicMotionEncoder(sonic_root=Path(cfg["sonic_root"]))
        self.controller = SonicPolicyBackend(
            env.model, env.data, adapter, sonic_root=Path(cfg["sonic_root"])
        )
        self._settle()
        self.t = 0  # control steps since the scored phase began
        self.physics_step = 0
        self._start_monitor()
        self._frame_cache = None

    def _settle(self):
        """collect_trial's 100-tick standing preparation (not scored)."""
        env, adapter, encoder, controller = self.env, self.adapter, self.encoder, self.controller
        pose = env.data.qpos[adapter.qa].copy()
        q = np.tile(pose[:29], (10, 1))
        dq = np.zeros_like(q)
        root = slice(adapter.rootqa + 3, adapter.rootqa + 7)
        quats = np.tile(env.data.qpos[root], (10, 1))
        encoder.reset_heading(quats[0], quats[0])
        controller.history.clear()
        controller.last_action[:] = 0
        controller.policy_ticks = 0
        controller.previous_time = None
        token = None
        for _ in range(SETTLE_TICKS):
            token, _ = encoder.encode_g1(q, dq, quats, env.data.qpos[root], playing=False)
            command, _ = controller.step(token, pose[29:])
            for _ in range(PHYSICS_PER_CONTROL):
                adapter.apply_command(command)
                env.step()
                adapter.check()
        # Holding this standing token and the settled hand pose keeps the robot in place.
        self.hold_action = np.r_[
            np.asarray(token, dtype=np.float64).reshape(64), self._hand_action_from_state()
        ].astype(np.float32)

    def _hand_action_from_state(self) -> np.ndarray:
        """Current hand servo targets in action order (thumb0..2, index0..1, middle0..1)."""
        return np.asarray(self.adapter.hand_targets, dtype=np.float64).copy()

    def _start_monitor(self):
        """Native OutcomeMonitor, without its evidence stream."""
        from fullspeed import case_seed  # noqa: F401  (keeps the reference import graph)
        from outcome_monitor import OutcomeMonitor

        root = self._tmp / f"ep-{time.time_ns()}"
        root.mkdir()
        identity = dict(task=self.internal_task, trial=0, checkpoint="xsteer")
        (root / "episode_manifest.json").write_text(
            __import__("json").dumps(
                dict(max_control_steps=int(HORIZON_S * CONTROL_HZ), control_hz=CONTROL_HZ)
            )
        )
        evidence = dict(status="accepted", task=self.internal_task)
        asset = copy.deepcopy(self.asset)
        asset["cases"] = [dict(sha256="xsteer-in-memory")]
        monitor = OutcomeMonitor(self.env, root, identity, evidence, asset)
        monitor.writer.close()
        monitor.stream.close()
        monitor.writer = _NullWriter()
        monitor.stream = _NullWriter()
        self.monitor = monitor
        self.native_status = monitor.result["status"]
        self.native_success_at = None
        shutil.rmtree(root, ignore_errors=True)

    # ------------------------------------------------------------------ stepping
    def step(self, action) -> None:
        """One 50 Hz control tick with a 78-D action (SONIC token64 + Dex3 hands14)."""
        a = np.asarray(action, dtype=np.float64).reshape(78)
        if not np.isfinite(a).all():
            raise ValueError("non-finite action")
        command, _ = self.controller.step(a[:64], a[64:])
        for _ in range(PHYSICS_PER_CONTROL):
            self.adapter.apply_command(command)
            self.env.step()
            self.physics_step += 1
            self._observe()
        self.t += 1
        self._frame_cache = None

    def _observe(self):
        m = self.monitor
        if self.native_status not in ("SUCCESS", "FAILURE", "INVALID"):
            m.step += 1
            m._observe(None)
            self.native_status = m.result["status"]
            if self.native_status == "SUCCESS" and self.native_success_at is None:
                self.native_success_at = self.t
        for hook in self.hooks:
            hook(self)

    @property
    def native_success(self) -> bool:
        return self.native_status == "SUCCESS"

    def fallen(self) -> bool:
        d, a = self.env.data, self.adapter
        th = a.fall_thresholds
        return bool(
            d.xpos[a.pelvis, 2] < th["fall_pelvis_m"]
            or d.xmat[a.pelvis].reshape(3, 3)[2, 2] < th["fall_up_cos"]
        )

    # ------------------------------------------------------------------ observations
    STATE_JOINTS = None

    def state46(self) -> np.ndarray:
        """observation.state in the dataset layout: 43 joints (modality.json order) + gravity."""
        from sonic_policy_backend import native_gravity_direction

        if DojoSim.STATE_JOINTS is None:
            models = runtime.read(runtime.UPSTREAM / "portable/evaluation/models.json")
            DojoSim.STATE_JOINTS = models["XR1"]["state_joint_names"]
        by = dict(zip(self.adapter.names, self.adapter.qa, strict=True))
        qa = np.array([by[n.removeprefix("g1_")] for n in DojoSim.STATE_JOINTS])
        d = self.env.data
        r = self.adapter.rootqa
        return np.r_[d.qpos[qa], native_gravity_direction(d.qpos[r + 3 : r + 7])].astype(np.float32)

    def state(self) -> np.ndarray:
        return self.state46()

    def frame(self) -> np.ndarray:
        if self._frame_cache is None:
            self._frame_cache = self._render()
        return self._frame_cache

    def _render(self) -> np.ndarray:
        import mujoco as mj

        if self.renderer_kind == "mujoco":
            if self._observation is None:
                self._observation = mj.Renderer(self.env.model, 480, 640)
            mj.mj_forward(self.env.model, self.env.data)
            opt = mj.MjvOption()
            opt.geomgroup[:] = 1
            opt.geomgroup[[2, 5]] = 0
            opt.sitegroup[:] = 0
            self._observation.update_scene(
                self.env.data, camera=int(self.env.camera_id), scene_option=opt
            )
            return self._observation.render().copy()
        if self._observation is None:
            from shared_renderer import SharedObservation

            if self._isaac_server is None:
                self._isaac_server = IsaacServer(self.gpu)
            os.environ["GUOBENCH_RENDER_SOCKET"] = str(self._isaac_server.socket)
            settings = {
                **runtime.capture_config()["rendering"],
                "task_id": self.internal_task,
                "save_observations": False,
            }
            out = self._tmp / f"obs-{time.time_ns()}"
            out.mkdir()
            self._observation = SharedObservation(self.env, settings, out)
        return np.asarray(self._observation.rgb(), dtype=np.uint8).copy()

    # ------------------------------------------------------------------ state
    def get_state(self) -> dict:
        import mujoco as mj

        spec = mj.mjtState.mjSTATE_INTEGRATION
        physics = np.empty(mj.mj_stateSize(self.env.model, spec))
        mj.mj_getState(self.env.model, self.env.data, physics, spec)
        ga = self.adapter.grasp_assist
        return {
            "task": self.public_task,
            "physics": physics,
            "hand_targets": self.adapter.hand_targets.copy(),
            "history": [{k: v.copy() for k, v in f.items()} for f in self.controller.history],
            "last_action": self.controller.last_action.copy(),
            "policy_ticks": self.controller.policy_ticks,
            "grasp_assist": _plain_state(ga),
            "whiteboard": self.env.whiteboard.erased.copy(),
            "magnet": (self.env.magnet.previous.copy(), self.env.magnet.previous_drag.copy()),
            "hold_action": self.hold_action.copy(),
            "t": self.t,
            "physics_step": self.physics_step,
            "native": (self.native_status, self.native_success_at),
            "monitor": _monitor_state(self.monitor),
        }

    def set_state(self, state: dict) -> None:
        import mujoco as mj

        if state["task"] != self.public_task:
            raise ValueError("cannot restore a snapshot from another task")
        state = copy.deepcopy(state)
        mj.mj_setState(
            self.env.model, self.env.data, state["physics"], mj.mjtState.mjSTATE_INTEGRATION
        )
        self.adapter.hand_targets[:] = state["hand_targets"]
        self.controller.history.clear()
        self.controller.history.extend(state["history"])
        self.controller.last_action[:] = state["last_action"]
        self.controller.policy_ticks = state["policy_ticks"]
        _restore_plain(self.adapter.grasp_assist, state["grasp_assist"])
        self.env.whiteboard.erased[:] = state["whiteboard"]
        for erased, gid in zip(self.env.whiteboard.erased, self.env.whiteboard.geoms, strict=True):
            self.env.model.geom_rgba[gid, 3] = (
                0 if erased else self.layout["model_geom_rgba"][gid, 3]
            )
        self.env.magnet.previous[:], self.env.magnet.previous_drag[:] = state["magnet"]
        self.t, self.physics_step = state["t"], state["physics_step"]
        self.hold_action = state["hold_action"].copy()
        self.native_status, self.native_success_at = state["native"]
        _restore_monitor(self.monitor, state["monitor"])
        mj.mj_forward(self.env.model, self.env.data)
        # mj_forward rewrites qacc_warmstart; put the saved integration state back exactly.
        mj.mj_setState(
            self.env.model, self.env.data, state["physics"], mj.mjtState.mjSTATE_INTEGRATION
        )
        self._frame_cache = None

    # ------------------------------------------------------------------ teardown
    def close_episode(self):
        if self._observation is not None:
            try:
                self._observation.close()
            except Exception:
                pass
            self._observation = None
        if self.env is not None:
            try:
                self.controller.close()
                self.encoder.close()
            except Exception:
                pass
            self.env.close()
            self.env = None

    def close(self):
        self.close_episode()
        if self._isaac_server is not None:
            self._isaac_server.close()
            self._isaac_server = None
        shutil.rmtree(self._tmp, ignore_errors=True)


# ---------------------------------------------------------------------- snapshot helpers
_SKIP = {
    "env",
    "model",
    "data",
    "m",
    "d",
    "o",
    "geo",
    "writer",
    "stream",
    "phys",
    "root",
    "machines_template",
}


_PRIMITIVE = (int, float, bool, str, bytes, type(None), np.generic)


def _snap(v, depth=0):
    """Comparable deep copy: helper objects become {"__obj__": {attr: snap}} dicts."""
    if isinstance(v, _PRIMITIVE) or isinstance(v, np.ndarray):
        return copy.deepcopy(v)
    if isinstance(v, dict):
        return {k: _snap(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return (
            type(v)(_snap(x, depth + 1) for x in v)
            if not hasattr(v, "_fields")
            else copy.deepcopy(v)
        )
    if isinstance(v, (set, frozenset)):
        return copy.deepcopy(v)
    if hasattr(v, "__dict__") and depth < 4 and not type(v).__module__.startswith("mujoco"):
        return {"__obj__": _plain_state(v, depth + 1)}
    return _Opaque(v)


class _Opaque:
    """A value kept by reference (compares equal to any other opaque value of its type)."""

    def __init__(self, v):
        self.v = v

    def __eq__(self, other):
        return type(other) is _Opaque and type(other.v) is type(self.v)

    def __deepcopy__(self, memo):
        return self


def _plain_state(obj, depth=0) -> dict:
    """Snapshot the plain (non-MuJoCo) attributes of a helper object."""
    out = {}
    for k, v in vars(obj).items():
        if k in _SKIP or type(v).__module__.startswith("mujoco") or callable(v):
            continue
        out[k] = _snap(v, depth)
    return out


def _unsnap(current, v):
    if isinstance(v, _Opaque):
        return v.v
    if isinstance(v, dict) and set(v) == {"__obj__"}:
        if current is not None and hasattr(current, "__dict__"):
            _restore_plain(current, v["__obj__"])
            return current
        raise ValueError("cannot rebuild a helper object that no longer exists")
    if isinstance(v, dict):
        cur = current if isinstance(current, dict) else {}
        return {k: _unsnap(cur.get(k), x) for k, x in v.items()}
    if isinstance(v, list):
        return [_unsnap(None, x) for x in v]
    if isinstance(v, tuple) and not hasattr(v, "_fields"):
        return tuple(_unsnap(None, x) for x in v)
    return copy.deepcopy(v)


def _restore_plain(obj, state: dict) -> None:
    for k, v in state.items():
        setattr(obj, k, _unsnap(getattr(obj, k, None), v))


def _monitor_state(monitor) -> dict:
    return {
        "monitor": _plain_state(monitor),
        "phys": _plain_state(monitor.phys) if monitor.phys else {},
    }


def _restore_monitor(monitor, state: dict) -> None:
    _restore_plain(monitor, state["monitor"])
    if monitor.phys is not None:
        _restore_plain(monitor.phys, state["phys"])
