"""RoboLab (Isaac Lab, DROID Franka) adapter.

One entry builds the scene file of ``entry.task`` (one Isaac Lab env per scene, rebuilt only
when the scene changes); ``task_kwargs = {"group", "condition"}`` selects the scored condition.
Actions follow RoboLab's DROID joint-position setup: 7 arm joint targets and a binary gripper
command in [0, 1] (0 open).
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from .runtime import app

app()  # Isaac Sim must start before isaaclab, robolab or torch extensions are imported

import numpy as np  # noqa: E402
import torch  # noqa: E402

from xsteer.platform import (  # noqa: E402
    Capabilities,
    PlatformAdapter,
    PrivilegedState,
    ResetObject,
    workspace_supported,
)
from xsteer.schema.annotation import CameraModel  # noqa: E402

from .objects import SCENE_OBJECTS  # noqa: E402
from .predicates import PREDICATES  # noqa: E402
from .scenes import SCENES  # noqa: E402
from .tasks.monitor import Monitor  # noqa: E402
from .tasks.scene_env import make_env  # noqa: E402

MAIN_CAMERA = "over_shoulder_left_camera"
CAMERAS = ["over_shoulder_left_camera", "wrist_cam"]
SETTLE_STEPS = 60
DAMP_EVERY = 10
MEASURE_STEPS = 8
WORKSPACE_XY = ((0.10, 0.95), (-0.65, 0.65))
# Large fixtures that rest on the floor or table and hold other objects.
FIXTURES = {"large_storage_rack", "heavydutysteelshelving_a01"}


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float64)


class RoboLabAdapter(PlatformAdapter):
    name = "robolab"
    capabilities = Capabilities(object_gt="gt", has_expert=False, arms=["main"], cameras=CAMERAS)

    def __init__(self) -> None:
        self.env = None
        self._task = None
        self.monitor: Monitor | None = None
        self._obs = None
        self._hold: torch.Tensor | None = None
        self._reset_cache: dict = {}

    # ------------------------------------------------------------------ build
    def _build(self, task: str) -> None:
        if self._task == task:
            return
        if self.env is not None:
            self.env.close()
        self.env, self.cfg = make_env(task)
        self._task = task
        self.objects = list(SCENE_OBJECTS[task.removeprefix("robolab_") + ".usda"])
        self.monitor = Monitor(self.env)
        self._reset_cache = {}

    def condition(self, entry):
        return SCENES[entry.task_kwargs["group"]].conditions[entry.task_kwargs["condition"]]

    # ------------------------------------------------------------------ episode
    def reset(self, entry, seed):
        self._build(entry.task)
        self.entry = entry
        key = seed
        if key not in self._reset_cache:
            self._obs, _ = self.env.reset(seed=seed)
            robot = self.env.scene["robot"]
            self._hold = torch.cat(
                [robot.data.joint_pos[:, :7].clone(), torch.zeros((1, 1), device=self.env.device)],
                1,
            )
            # Settle with periodic damping (round fruit rocks for seconds), then measure the
            # residual motion over a few undamped steps.
            for i in range(SETTLE_STEPS):
                self._obs = self.env.step(self._hold)[0]
                if (i + 1) % DAMP_EVERY == 0:
                    self._zero_object_velocities()
            poses = self._poses()
            for _ in range(MEASURE_STEPS):
                self._obs = self.env.step(self._hold)[0]
            self._settle_speeds = self._speeds(poses, MEASURE_STEPS * self.env.step_dt)
            state = self._raw_state()
            # Round so later resets restore one canonical snapshot (GPU contacts are not
            # bitwise deterministic); velocities after settling are ~0 and are zeroed.
            for kind in ("rigid_object", "articulation"):
                for asset in state[kind].values():
                    for k, v in asset.items():
                        asset[k] = np.zeros_like(v) if "vel" in k else np.round(v, 5)
            self._reset_cache[key] = (state, self._hold.clone(), self._settle_speeds)
        state, hold, self._settle_speeds = self._reset_cache[key]
        self._hold = hold.clone()
        self._write_state(state)
        cond = self.condition(entry)
        self.monitor.reset([*cond.steps, *cond.forbid])
        return self._policy_obs()

    def _zero_object_velocities(self):
        for name in self.objects:
            obj = self.env.scene[name]
            obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.env.device))

    def _poses(self):
        return {
            n: (
                self.env.scene[n].data.root_pos_w[0].clone(),
                self.env.scene[n].data.root_quat_w[0].clone(),
            )
            for n in self.objects
        }

    def _speeds(self, before, dt):
        """Mean linear and angular speed from the displacement over ``dt``.

        PhysX reports ~3 cm/s of contact jitter in the velocity buffers of objects that do not
        move at all (positions constant to 0.1 mm), so speeds come from poses.
        """
        out = {}
        for name, (p0, q0) in before.items():
            d = self.env.scene[name].data
            lin = float(torch.linalg.norm(d.root_pos_w[0] - p0)) / dt
            dot = float(torch.abs(torch.dot(d.root_quat_w[0], q0)).clamp(max=1.0))
            out[name] = (lin, 2.0 * float(np.arccos(dot)) / dt)
        return out

    def step(self, action):
        a = torch.as_tensor(
            np.asarray(action, dtype=np.float32).reshape(1, -1), device=self.env.device
        )
        self._obs = self.env.step(a)[0]
        self._hold = a.clone()
        self.monitor.update()
        return self._policy_obs()

    def noop_action(self):
        return _np(self._hold).reshape(-1).astype(np.float32)

    def _policy_obs(self) -> dict[str, Any]:
        out = {}
        for cam, img in self._obs["image_obs"].items():
            out[f"{cam}_rgb"] = img[0].detach().cpu().numpy().astype(np.uint8)
        for k, v in self._obs["proprio_obs"].items():
            out[k] = _np(v).reshape(-1).astype(np.float32)
        out["instruction"] = self.condition(self.entry).instruction
        return out

    def frame(self):
        return self._obs["image_obs"][MAIN_CAMERA][0].detach().cpu().numpy().astype(np.uint8)

    # ------------------------------------------------------------------ scoring
    def check_success(self, entry):
        if entry.success_predicate is not None:
            ok = PREDICATES[entry.success_predicate](self.privileged_state(), entry)
            return {"success": bool(ok), "rubric": {}}
        rubric = self.monitor.rubric(self.condition(entry))
        return {"success": all(rubric.values()), "rubric": rubric}

    # ------------------------------------------------------------------ state
    def _raw_state(self) -> dict:
        st = self.env.scene.get_state(is_relative=True)
        out = {}
        for kind in ("rigid_object", "articulation"):
            out[kind] = {
                name: {k: _np(v) for k, v in asset.items()} for name, asset in st[kind].items()
            }
        return out

    def _write_state(self, state: dict) -> None:
        dev = self.env.device
        st = {"deformable_object": {}}
        for kind in ("rigid_object", "articulation"):
            st[kind] = {
                name: {k: torch.as_tensor(v, dtype=torch.float32, device=dev) for k, v in a.items()}
                for name, a in state[kind].items()
            }
        self.env.scene.reset_to(st, is_relative=True)
        robot = self.env.scene["robot"]
        robot.set_joint_position_target(st["articulation"]["robot"]["joint_position"])
        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        self.env.scene.update(dt=0.0)
        self._obs = self.env.observation_manager.compute()

    def get_state(self):
        return {
            "task": self._task,
            "physics": self._raw_state(),
            "monitor": self.monitor.get(),
            "hold": _np(self._hold),
        }

    def set_state(self, state):
        if state["task"] != self._task:
            raise ValueError("cannot restore a snapshot from another scene")
        state = deepcopy(state)
        self._write_state(state["physics"])
        self.monitor.set(state["monitor"])
        self._hold = torch.as_tensor(state["hold"], dtype=torch.float32, device=self.env.device)

    # ------------------------------------------------------------------ ground truth
    @property
    def table_top(self) -> float:
        from robolab.core.world.world_state import get_world

        corners, _ = get_world(self.env).get_bbox("table")
        return float(corners[0][:, 2].max())

    def table_xy(self, margin: float = 0.0):
        from robolab.core.world.world_state import get_world

        c, _ = get_world(self.env).get_bbox("table")
        c = c[0]
        return (
            (float(c[:, 0].min()) + margin, float(c[:, 0].max()) - margin),
            (float(c[:, 1].min()) + margin, float(c[:, 1].max()) - margin),
        )

    def free_spot(self, name: str):
        """A table point at least 0.12 m from every other object (for "out" steps)."""
        others = [
            _np(self.env.scene[n].data.root_pos_w[0] - self.env.scene.env_origins[0])[:2]
            for n in self.objects
            if n != name
        ]
        for x in np.arange(0.30, 0.70, 0.04):
            for y in np.arange(-0.35, 0.36, 0.05):
                if all(np.hypot(x - o[0], y - o[1]) > 0.12 for o in others):
                    return float(x), float(y)
        raise RuntimeError("no free table spot")

    def privileged_state(self) -> PrivilegedState:
        prop = self._obs["proprio_obs"]
        tcp = np.r_[_np(prop["eef_pos"]).reshape(3), _np(prop["eef_quat"]).reshape(4)]
        grip = float(np.clip(1.0 - _np(prop["gripper_pos"]).reshape(-1)[0], 0.0, 1.0))
        origin = self.env.scene.env_origins[0]
        objects = {}
        for n in self.objects:
            d = self.env.scene[n].data
            objects[n] = np.r_[_np(d.root_pos_w[0] - origin), _np(d.root_quat_w[0])]
        return PrivilegedState(
            t=self.monitor.t,
            ee_pose={"main": tcp},
            gripper={"main": grip},
            cameras=self._cameras(),
            object_pose=objects,
            extras={"events": dict(self.monitor.first)},
        )

    def _cameras(self) -> dict[str, CameraModel]:
        cams = {}
        origin = _np(self.env.scene.env_origins[0])
        for name in CAMERAS:
            if name not in self.env.scene.sensors:
                continue
            cam = self.env.scene.sensors[name]
            K = _np(cam.data.intrinsic_matrices[0])
            h, w = cam.data.image_shape
            from scipy.spatial.transform import Rotation as R

            q = _np(cam.data.quat_w_ros[0])  # wxyz, OpenCV axes
            T = np.eye(4)
            T[:3, :3] = R.from_quat([q[1], q[2], q[3], q[0]]).as_matrix()
            T[:3, 3] = _np(cam.data.pos_w[0]) - origin
            cams[name] = CameraModel(name=name, width=int(w), height=int(h), K=K, T_world_cam=T)
        return cams

    def reset_objects(self):
        from robolab.core.world.world_state import get_world

        world = get_world(self.env)
        supports = ["table", *self.objects]
        pairs = []
        for obj in self.objects:
            for sup in supports:
                if sup != obj and bool(world.is_supported_on_surface(obj, sup, env_id=0)):
                    pairs.append((obj, sup))
        # Objects resting on static scene geometry that is not a rigid object (utensil holders,
        # shelves, the table mesh where the support test misses thin bases) count as supported
        # when they sit above the table top and are at rest.
        top = self.table_top
        for obj in self.objects:
            corners, _ = world.get_bbox(obj)
            lin, ang = self._settle_speeds[obj]
            if float(corners[0][:, 2].min()) >= top - 0.03 and lin <= 0.01 and ang <= 0.1:
                pairs.append((obj, "table"))
        supported = workspace_supported(pairs, {"table", *FIXTURES})
        out = {}
        for obj in self.objects:
            lin, ang = self._settle_speeds[obj]
            out[obj] = ResetObject(
                supported=obj in supported or obj in FIXTURES, linear_speed=lin, angular_speed=ang
            )
        return out

    def reset_issues(self):
        issues = []
        (x0, x1), (y0, y1) = WORKSPACE_XY
        origin = self.env.scene.env_origins[0]
        for n in self.objects:
            if n in FIXTURES:
                continue
            x, y, _ = _np(self.env.scene[n].data.root_pos_w[0] - origin)
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                issues.append(f"{n} is outside the table area ({x:.2f}, {y:.2f})")
        return issues

    def is_official_task(self, entry) -> bool:
        return False
