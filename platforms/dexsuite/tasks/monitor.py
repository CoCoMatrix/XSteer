"""Score scene conditions from simulator ground truth.

The monitor runs after every control step. It records, for every step any condition of the scene
uses, the first control step at which it held. All conditions of a group share this log, so the
snapshot of a solved A episode can be scored as B (check_task's distinguishability check).

A condition succeeds when every step has held at some point, the final steps hold now, ordered
steps first held in the listed order, kept objects stayed within 2 cm, no avoided block was
touched, pushed objects were never lifted, and the TCP never reached a forbidden marker.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch

from ..spec import Condition, Scene, Step
from .scene_env import entity_aabb

REST_LIN = 0.05  # m/s
REST_ANG = 1.5  # rad/s; mesh contacts keep resting fruit rocking at about 0.5-0.8 rad/s
KEEP_TOL = 0.02  # m
LIFT_LIMIT = 0.03  # m, pushed objects
REACH_TOL = 0.05  # m, never_reach
ON_BELOW = 0.015  # an object resting on a support may sink this far into its top
ON_ABOVE = 0.03


def _np(x) -> np.ndarray:
    return x.detach().cpu().numpy().astype(np.float64).reshape(-1)


class Monitor:
    def __init__(self, env, robot_links: set[int], link_owner: dict[int, str]):
        self.env = env
        self.scene: Scene = env.SCENE
        self.robot_links = robot_links
        self.link_owner = link_owner
        self.atoms = {step.key: step for step in self.scene.atoms()}
        self.movable = [o.name for o in self.scene.objects if not o.fixed]
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        self.t = 0
        self.first: dict[str, int | None] = dict.fromkeys(self.atoms)
        self.initial = {name: self._pos(name) for name in self.movable}
        self.max_lift = dict.fromkeys(self.scene.history_objects(), 0.0)
        self.touched = dict.fromkeys(self.scene.avoid_blocks(), False)
        self.reached = dict.fromkeys(self.scene.never_reach_markers(), False)
        self.held: list[str] = []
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
                "reached": self.reached,
                "held": self.held,
            }
        )

    def set(self, state: dict) -> None:
        state = deepcopy(state)
        self.t = state["t"]
        self.first = state["first"]
        self.initial = {k: np.asarray(v) for k, v in state["initial"].items()}
        self.max_lift, self.touched = state["max_lift"], state["touched"]
        self.reached, self.held = state["reached"], state["held"]

    def update(self) -> None:
        """Call after each control step."""
        self.t += 1
        self._update_flags()
        self._latch()

    # ------------------------------------------------------------------ world
    def _pos(self, name: str) -> np.ndarray:
        return _np(self.env.entities[name].get_pos())

    def _aabb(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = entity_aabb(self.env.entities[name])
        return _np(lo), _np(hi)

    def _speed(self, name: str) -> tuple[float, float]:
        ent = self.env.entities[name]
        return float(np.linalg.norm(_np(ent.get_vel()))), float(np.linalg.norm(_np(ent.get_ang())))

    def tcp(self) -> np.ndarray:
        return _np(self.env.robot.get_obs()["gripper"]["tcp_pos"])

    def _marker(self, name: str) -> np.ndarray:
        return self.env.marker_pos[name].numpy().astype(np.float64)

    def _support_z(self, name: str) -> float:
        return float(self.scene.marker(name).support_z)

    def _contacts(self) -> list[tuple[str, str]]:
        """Pairs of named things in contact after the last physics step."""
        pairs = []
        for name in [*self.movable, *self.touched]:
            contacts = self.env.entities[name].get_contacts()
            for a, b in zip(
                _np(contacts["link_a"]).astype(int),
                _np(contacts["link_b"]).astype(int),
                strict=False,
            ):
                for link in (a, b):
                    owner = "robot" if link in self.robot_links else self.link_owner.get(link)
                    if owner and owner != name:
                        pairs.append((name, owner))
        return pairs

    def _update_flags(self) -> None:
        pairs = self._contacts()
        self.held = sorted({a for a, b in pairs if b == "robot" and a in self.movable})
        for block in self.touched:
            if any(a == block or b == block for a, b in pairs):
                self.touched[block] = True
        for name in self.max_lift:
            lo, _ = self._aabb(name)
            height = float(lo[2]) - float(self.scene.obj(name).z)
            pushes = [s for s in self.atoms.values() if s.kind == "push" and s.obj == name]
            if (
                height < 0.01
                and self.resting(name)
                and not any(self._at_push_goal(s) for s in pushes)
            ):
                # Back at rest on its support away from the goal: a later push starts clean,
                # so "lift, set down, then push" counts while "carry it to the goal" does not.
                self.max_lift[name] = 0.0
            self.max_lift[name] = max(self.max_lift[name], height)
        if self.reached:
            tcp = self.tcp()
            for marker in self.reached:
                if np.linalg.norm(tcp - self._marker(marker)) <= REACH_TOL:
                    self.reached[marker] = True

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
            if step.target in self.env.marker_pos:
                point = self._marker(step.target)
            else:
                lo, hi = self._aabb(step.target)
                point = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]])
            return bool(np.linalg.norm(self.tcp() - point) <= step.tol)
        if kind == "via":
            point = self.tcp() if step.obj == "tcp" else self._pos(step.obj)
            lo, hi = (t.numpy() for t in self.env.region(step.target))
            return bool(np.all(point >= lo) and np.all(point <= hi))
        pos = self._pos(step.obj)
        if kind == "lift":
            return bool(np.linalg.norm(pos - self._marker(step.target)) <= step.tol)
        if kind == "drill":
            raise NotImplementedError("drill steps need the drill tip pose")
        if not self.resting(step.obj):
            return False
        lo, _ = self._aabb(step.obj)
        if kind in ("place", "push"):
            return self._at_push_goal(step, lo, pos)
        return self._in_or_on(step, pos, lo)

    def _at_push_goal(self, step: Step, lo=None, pos=None) -> bool:
        """place/push geometry: resting on the marker's support within tol (any of "a|b")."""
        if pos is None:
            pos, lo = self._pos(step.obj), self._aabb(step.obj)[0]
        return any(
            np.linalg.norm(pos[:2] - self._marker(t)[:2]) <= step.tol
            and -0.01 <= lo[2] - self._support_z(t) <= 0.02
            for t in step.target.split("|")
        )

    def _in_or_on(self, step: Step, pos, lo) -> bool:
        kind = step.kind
        if kind == "stack":
            below = self._pos(step.target)
            size = self.scene.obj(step.obj).size
            near = np.linalg.norm(pos[:2] - below[:2]) <= 0.02
            level = abs(pos[2] - below[2] - size) <= 0.01
            return bool(near and level and self.resting(step.target))
        s_lo, s_hi = self._support_aabb(step.target)
        margin = step.tol
        inside = (
            s_lo[0] + margin <= pos[0] <= s_hi[0] - margin
            and s_lo[1] + margin <= pos[1] <= s_hi[1] - margin
        )
        if kind == "in":
            return bool(inside and s_lo[2] - 0.01 <= pos[2] <= s_hi[2])
        if kind == "on":
            return bool(inside and -ON_BELOW <= lo[2] - s_hi[2] <= ON_ABOVE)
        raise ValueError(f"unknown step kind {kind!r}")

    def _support_aabb(self, name: str):
        colliders = getattr(self.env, "_mat_collider", {})
        if name in colliders:
            lo, hi = entity_aabb(colliders[name])
            return _np(lo), _np(hi)
        lo, hi = self._aabb(name)
        if self.scene.obj(name).asset == "kitchen/pan":
            # The pan lies flat with its handle towards the robot (-x); its box includes the
            # handle. Keep the round basin: a square as wide as the pan at the far (+x) end.
            lo = lo.copy()
            lo[0] = hi[0] - (hi[1] - lo[1])
        return lo, hi

    def kept(self, name: str) -> bool:
        now = self._pos(name)
        start = self.initial[name]
        return bool(
            np.linalg.norm(now[:2] - start[:2]) <= KEEP_TOL and abs(now[2] - start[2]) <= KEEP_TOL
        )

    # ------------------------------------------------------------------ scoring
    def rubric(self, cond: Condition) -> dict[str, bool]:
        items: dict[str, bool] = {}
        for i, step in enumerate(cond.steps):
            done = self.first[step.key] is not None
            if step.final:
                done = done and self.holds(step)
            items[f"step{i + 1}:{step.kind}:{step.obj}:{step.target}"] = done
            if step.kind == "push" and step.final:
                # Latching already required a clean push; this catches lifting it afterwards.
                items[f"step{i + 1}:not_lifted"] = self.max_lift[step.obj] <= LIFT_LIMIT
        if cond.ordered:
            times = [self.first[s.key] for s in cond.steps]
            items["order"] = None not in times and all(
                a <= b for a, b in zip(times, times[1:], strict=False)
            )
        for name in cond.keep:
            items[f"keep:{name}"] = self.kept(name)
        for block in cond.avoid:
            items[f"avoid:{block}"] = not self.touched[block]
        for marker in cond.never_reach:
            items[f"never_reach:{marker}"] = not self.reached[marker]
        return items

    def success(self, cond: Condition) -> bool:
        return all(self.rubric(cond).values())


def as_tensor(x) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float32)
