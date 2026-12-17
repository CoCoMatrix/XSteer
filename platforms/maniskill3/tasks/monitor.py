"""Score scene conditions from simulator ground truth.

The monitor runs after every control step. It records, for every step any condition of the scene
uses, the first control step at which it held. All conditions of a group share this log, so the
snapshot of a solved A episode can be scored as B (check_task's distinguishability check).

A condition succeeds when every step has held at some point, the final steps hold now, ordered
steps first held in the listed order, kept objects stayed within 2 cm, no avoided wall was
touched, and pushed objects were not carried to their goal.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from ..spec import Condition, Scene, Step

REST_LIN = 0.02  # m/s; StackCube and PlaceSphere use 0.01 with their is_static
REST_ANG = 0.5  # rad/s, as the mother tasks
KEEP_TOL = 0.02  # m
LIFT_LIMIT = 0.02  # m, a pushed object may leave the table this much
SUPPORT_TOL = 0.006  # m, bottom of an object resting on a surface
CONTACT_FORCE = 1e-3  # N


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


class Monitor:
    def __init__(self, env):
        self.env = env  # the unwrapped SceneTask
        self.scene: Scene = env.SCENE
        self.atoms = {step.key: step for step in self.scene.atoms()}
        self.movable = [o.name for o in self.scene.objects if not o.fixed]
        self.robot_links = list(env.agent.robot.get_links())
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.t = 0
        self.first: dict[str, int | None] = dict.fromkeys(self.atoms)
        self.initial = {name: self._pos(name) for name in self.movable}
        self.max_lift = dict.fromkeys(self.scene.pushed_objects(), 0.0)
        self.touched = dict.fromkeys(self.scene.avoid_walls(), False)
        self.held: list[str] = []
        self.prev = {name: self._pose(name) for name in self.movable}
        self.vel = {name: (0.0, 0.0) for name in self.movable}
        self._update_flags()
        self._latch()

    def get(self) -> dict:
        return deepcopy(
            {
                "t": self.t,
                "first": self.first,
                "initial": {k: v.tolist() for k, v in self.initial.items()},
                "max_lift": self.max_lift,
                "touched": self.touched,
                "held": self.held,
                "prev": {k: [p.tolist(), q.tolist()] for k, (p, q) in self.prev.items()},
                "vel": self.vel,
            }
        )

    def set(self, state: dict) -> None:
        state = deepcopy(state)
        self.t = state["t"]
        self.first = state["first"]
        self.initial = {k: np.asarray(v) for k, v in state["initial"].items()}
        self.max_lift, self.touched, self.held = state["max_lift"], state["touched"], state["held"]
        self.prev = {k: (np.asarray(p), np.asarray(q)) for k, (p, q) in state["prev"].items()}
        self.vel = {k: tuple(v) for k, v in state["vel"].items()}

    def update(self) -> None:
        """Call after each control step."""
        self.t += 1
        self._track_velocity()
        self._update_flags()
        self._latch()

    # ------------------------------------------------------------------ world
    def actor(self, name: str):
        return self.env.objs[name]

    def _pos(self, name: str) -> np.ndarray:
        return _np(self.actor(name).pose.p)

    def aabb(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        actor = self.env.objs.get(name) or self.env.walls[name]
        mesh = actor.get_first_collision_mesh(to_world_frame=True)
        return np.asarray(mesh.bounds[0], float), np.asarray(mesh.bounds[1], float)

    def _pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        pose = self.actor(name).pose
        return _np(pose.p), _np(pose.q)

    def _track_velocity(self) -> None:
        """Speeds from the pose change over one control step.

        PhysX CPU keeps reporting a residual velocity (about 0.03 m/s, 0.4 rad/s) for boxes
        resting in a three-high tower that does not move at all, so the reported velocity
        cannot tell rest; the pose change can.
        """
        dt = float(self.env.control_timestep)
        for name in self.movable:
            p, q = self._pose(name)
            p0, q0 = self.prev[name]
            dot = min(1.0, abs(float(np.dot(q, q0))))
            self.vel[name] = (float(np.linalg.norm(p - p0)) / dt, 2.0 * float(np.arccos(dot)) / dt)
            self.prev[name] = (p, q)

    def _speed(self, name: str) -> tuple[float, float]:
        return self.vel[name]

    def tcp(self) -> np.ndarray:
        return _np(self.env.agent.tcp.pose.p)

    def _touching(self, a, b) -> bool:
        force = self.env.scene.get_pairwise_contact_forces(a, b)
        return float(np.linalg.norm(_np(force))) > CONTACT_FORCE

    def _robot_touches(self, actor) -> bool:
        return any(self._touching(actor, link) for link in self.robot_links)

    def _update_flags(self) -> None:
        self.held = sorted(n for n in self.movable if self._robot_touches(self.actor(n)))
        for wall in self.touched:
            if self.touched[wall]:
                continue
            w = self.env.walls[wall]
            if self._robot_touches(w) or any(
                self._touching(w, self.actor(n)) for n in self.movable
            ):
                self.touched[wall] = True
        for name in self.max_lift:
            height = float(self.aabb(name)[0][2])
            pushes = [s for s in self.atoms.values() if s.kind == "push" and s.obj == name]
            if height < 0.01 and self.resting(name) and not any(self._on_marker(s) for s in pushes):
                # Back at rest on the table away from the goal: a later push starts clean, so
                # "lift, set down, then push" counts while "carry it to the goal" does not.
                self.max_lift[name] = 0.0
            self.max_lift[name] = max(self.max_lift[name], height)

    def _latch(self) -> None:
        for key, step in self.atoms.items():
            if self.first[key] is None and self.holds(step):
                if step.kind == "push" and self.max_lift[step.obj] > LIFT_LIMIT:
                    continue  # reached the goal, but carried there
                self.first[key] = self.t

    # ------------------------------------------------------------------ predicates
    def resting(self, name: str) -> bool:
        lin, ang = self._speed(name)
        return lin < REST_LIN and ang < REST_ANG and name not in self.held

    def holds(self, step: Step) -> bool:
        kind = step.kind
        if kind == "reach":
            return bool(np.linalg.norm(self.tcp() - self.env.marker_xyz(step.target)) <= step.tol)
        if kind == "via":
            point = self.tcp() if step.obj == "tcp" else self._pos(step.obj)
            lo, hi = self.env.region_box(step.target)
            return bool(np.all(point >= lo) and np.all(point <= hi))
        if kind == "lift":
            return bool(
                np.linalg.norm(self._pos(step.obj) - self.env.marker_xyz(step.target)) <= step.tol
            )
        if kind == "grasp":
            return self._grasped_at(step)
        if not self.resting(step.obj):
            return False
        if kind in ("place", "push"):
            return self._on_marker(step)
        if kind == "stack":
            return self._stacked(step)
        if kind == "in":
            return self._in_bin(step)
        raise ValueError(f"unknown step kind {kind!r}")

    def _on_marker(self, step: Step) -> bool:
        """Resting on the table within tol of the marker (any of "a|b")."""
        pos, bottom = self._pos(step.obj), self.aabb(step.obj)[0][2]
        return bool(bottom <= SUPPORT_TOL) and any(
            np.linalg.norm(pos[:2] - self.env.marker_xyz(t)[:2]) <= step.tol
            for t in step.target.split("|")
        )

    def _stacked(self, step: Step) -> bool:
        lo, _ = self.aabb(step.obj)
        _, below_hi = self.aabb(step.target)
        pos, below = self._pos(step.obj), self._pos(step.target)
        centred = np.linalg.norm(pos[:2] - below[:2]) <= step.tol + 0.01
        level = abs(lo[2] - below_hi[2]) <= SUPPORT_TOL
        return bool(centred and level and self.resting(step.target))

    def _in_bin(self, step: Step) -> bool:
        b = self.scene.obj(step.target)
        center = _np(self.env.objs[step.target].pose.p)
        pos, lo = self._pos(step.obj), self.aabb(step.obj)[0]
        inside = np.all(np.abs(pos[:2] - center[:2]) <= b.half)
        on_floor = lo[2] <= center[2] + 0.005 + SUPPORT_TOL  # the floor is 5 mm thick
        return bool(inside and on_floor)

    def _grasped_at(self, step: Step) -> bool:
        """Held by the gripper, the TCP in the named outer quarter of the object's long axis."""
        actor = self.actor(step.obj)
        if not bool(self.env.agent.is_grasping(actor).any()):
            return False
        half = self.scene.obj(step.obj).half
        long_half = max(half) if isinstance(half, (tuple, list)) else half
        axis = int(np.argmax(half)) if isinstance(half, (tuple, list)) else 1
        local = actor.pose.inv() * self.env.agent.tcp.pose
        u = float(_np(local.p)[axis])
        if step.target == "left_end":  # -y is the left of the front camera image
            return u <= -long_half / 2
        if step.target == "right_end":
            return u >= long_half / 2
        raise ValueError(f"unknown grasp section {step.target!r}")

    def kept(self, name: str) -> bool:
        return bool(np.linalg.norm(self._pos(name) - self.initial[name]) <= KEEP_TOL)

    # ------------------------------------------------------------------ scoring
    def rubric(self, cond: Condition) -> dict[str, bool]:
        items: dict[str, bool] = {}
        for i, step in enumerate(cond.steps):
            done = self.first[step.key] is not None
            if step.final:
                done = done and self.holds(step)
            items[f"step{i + 1}:{step.kind}:{step.obj}:{step.target}"] = done
            if step.kind == "push" and step.final:
                items[f"step{i + 1}:not_lifted"] = self.max_lift[step.obj] <= LIFT_LIMIT
        if cond.ordered:
            times = [self.first[s.key] for s in cond.steps]
            items["order"] = None not in times and all(
                a <= b for a, b in zip(times, times[1:], strict=False)
            )
        for name in cond.keep:
            items[f"keep:{name}"] = self.kept(name)
        for wall in cond.avoid:
            items[f"avoid:{wall}"] = not self.touched[wall]
        return items

    def events(self) -> dict[str, int | None]:
        return dict(self.first)
