"""Per-control-step event log and condition scoring for HumanoidDojo task variants.

Receptacle geometry is the official scorer's: surfaces are ``outcome_physics.TOPS`` geoms
(the collision top of each table/shelf), containers are ``outcome_physics.BASES`` geoms
(the floor of each sink/bin/basket). Thresholds follow the official outcome rules where
they exist: the object must be released (no robot contact), slow (<= 0.08 m/s,
<= 0.25 rad/s as in outcome_physics.Physics.stable), and a final state must hold for the
official 1 s confirmation window.
"""

from __future__ import annotations

import numpy as np

from ..spec import Condition, Scene, Step

CONFIRM_STEPS = 50  # 1.0 s at 50 Hz, the official confirmation_s
LIN_SLOW, ANG_SLOW = 0.08, 0.25
KEEP_TOL = 0.03
MARGIN_ON = 0.02  # object centre must be this far inside a surface footprint
MARGIN_IN = 0.01
HALF_GAP = 0.03  # a half-surface condition needs the centre this far past the midline


class Geometry:
    """Collision-geometry lookups on one compiled scene."""

    def __init__(self, sim):
        import mujoco as mj

        if getattr(sim, "family", "main") == "main":
            from outcome_physics import BASES, TOPS
        else:  # five-finger scenes: body containers and WujiSim.extra_tops only
            BASES, TOPS = {}, {}

        self.sim, self.m, self.d, self.mj = sim, sim.env.model, sim.env.data, mj
        self.tops, self.bases = dict(TOPS), dict(BASES)
        m = self.m
        pelvis = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, "g1_pelvis")
        root = int(m.body_rootid[pelvis])
        self.robot_bodies = {b for b in range(m.nbody) if int(m.body_rootid[b]) == root}
        self.tops.update(getattr(sim, "extra_tops", {}))
        self.robot_geom = np.array(
            [int(m.geom_bodyid[g]) in self.robot_bodies for g in range(m.ngeom)] + [False]
        )
        self._subtree = {}
        spawn = sim.env.task.get("robot_spawn") or {}
        yaw = float(spawn.get("yaw", 0.0))
        self.forward = np.array([np.cos(yaw), np.sin(yaw)])
        self.left = np.array([-np.sin(yaw), np.cos(yaw)])

    # ------------------------------------------------------------------ bodies
    def matching(self, pattern: str) -> list[str]:
        """Free bodies matching ``prefix*`` (category steps), sorted by name."""
        prefix = pattern.rstrip("*")
        return sorted(
            self.m.body(b).name
            for b in range(self.m.nbody)
            if self.m.body(b).name.startswith(prefix)
            and self.m.body_jntadr[b] >= 0
            and self.m.jnt_type[self.m.body_jntadr[b]] == self.mj.mjtJoint.mjJNT_FREE
        )

    def body(self, name: str) -> int:
        b = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_BODY, name)
        if b < 0:
            raise KeyError(f"no body {name}")
        return b

    def subtree(self, name: str) -> set[int]:
        if name not in self._subtree:
            root = self.body(name)
            ids = {root}
            for b in range(root + 1, self.m.nbody):
                if int(self.m.body_parentid[b]) in ids:
                    ids.add(b)
            self._subtree[name] = ids
        return self._subtree[name]

    def geoms(self, name: str) -> list[int]:
        bodies = self.subtree(name)
        return [
            g
            for g in range(self.m.ngeom)
            if int(self.m.geom_bodyid[g]) in bodies
            and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])
        ]

    def free_joint(self, name: str) -> int:
        b = self.body(name)
        for j in range(
            int(self.m.body_jntadr[b]), int(self.m.body_jntadr[b] + self.m.body_jntnum[b])
        ):
            if self.m.jnt_type[j] == self.mj.mjtJoint.mjJNT_FREE:
                return j
        raise ValueError(f"{name} has no free joint in this task model")

    def aabb(self, geoms) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = [], []
        for g in geoms:
            R = self.d.geom_xmat[g].reshape(3, 3)
            c = self.d.geom_xpos[g] + R @ self.m.geom_aabb[g, :3]
            e = np.abs(R) @ self.m.geom_aabb[g, 3:]
            lo.append(c - e)
            hi.append(c + e)
        return np.min(lo, axis=0), np.max(hi, axis=0)

    def com(self, name: str) -> np.ndarray:
        return self.d.subtree_com[self.body(name)].copy()

    def speed(self, name: str) -> tuple[float, float]:
        v = np.empty(6)
        self.mj.mj_objectVelocity(self.m, self.d, self.mj.mjtObj.mjOBJ_BODY, self.body(name), v, 0)
        return float(np.linalg.norm(v[3:])), float(np.linalg.norm(v[:3]))

    def touched_by_robot(self, name: str) -> bool:
        own = np.zeros(self.m.ngeom + 1, dtype=bool)
        own[self.geoms(name)] = True
        n = self.d.ncon
        if not n:
            return False
        pairs = np.maximum(np.asarray(self.d.contact.geom)[:n], -1)
        hit = (own[pairs[:, 0]] & self.robot_geom[pairs[:, 1]]) | (
            own[pairs[:, 1]] & self.robot_geom[pairs[:, 0]]
        )
        return bool(hit.any())

    def contacts_of(self, name: str) -> set[int]:
        """Bodies (outside ``name``) in contact with it."""
        own = set(self.geoms(name))
        out = set()
        for i in range(self.d.ncon):
            a, b = (int(x) for x in self.d.contact.geom[i])
            if a in own and b not in own and b >= 0:
                out.add(int(self.m.geom_bodyid[b]))
            elif b in own and a not in own and a >= 0:
                out.add(int(self.m.geom_bodyid[a]))
        return out

    # ------------------------------------------------------------------ receptacles
    def receptacle(self, name: str) -> tuple[int | None, bool]:
        """(geom id, is_container) for a TOPS surface or a BASES container floor.

        Any other free or fixed body (five-finger scenes: mug, tray, paper cup, dustpan) is a
        container whose cavity is its collision AABB: geom id None, floor = AABB bottom.
        """
        if name in self.bases:
            gname, inside = self.bases[name], True
        elif name in self.tops:
            gname, inside = self.tops[name], False
        else:
            self.body(name)
            return None, True
        g = (
            int(gname[1:])
            if gname.startswith("#")
            else self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_GEOM, gname)
        )
        if g < 0:
            raise KeyError(f"geom {gname} missing")
        return g, inside

    def support_body(self, name: str) -> int:
        g, _ = self.receptacle(name)
        return self.body(name) if g is None else int(self.m.geom_bodyid[g])

    def footprint(self, name: str):
        """(centre xy, half extents along (forward, left), top z) of a receptacle.

        For body receptacles "top" is the cavity floor (AABB bottom)."""
        g, _ = self.receptacle(name)
        lo, hi = self.aabb([g] if g is not None else self.geoms(name))
        centre = (lo[:2] + hi[:2]) / 2
        half = (hi[:2] - lo[:2]) / 2
        # half extents projected on the spawn axes (receptacles are axis aligned in world)
        hf = abs(self.forward[0]) * half[0] + abs(self.forward[1]) * half[1]
        hl = abs(self.left[0]) * half[0] + abs(self.left[1]) * half[1]
        return centre, np.array([hf, hl]), float(hi[2] if g is not None else lo[2])

    def local(self, name: str, xy) -> np.ndarray:
        centre, _, _ = self.footprint(name)
        d = np.asarray(xy[:2]) - centre
        return np.array([d @ self.forward, d @ self.left])

    def world(self, name: str, fl) -> np.ndarray:
        centre, _, _ = self.footprint(name)
        return centre + fl[0] * self.forward + fl[1] * self.left


class Monitor:
    """Logs the first time each step of a scene holds and how long final steps have held."""

    def __init__(self, sim, scene: Scene | None):
        self.sim, self.scene = sim, scene
        self.geo = Geometry(sim)
        self.steps = scene.all_steps() if scene else []
        self.reset()

    def reset(self):
        self.t = 0
        self.first: dict[str, int | None] = {s.key: None for s in self.steps}
        self.since: dict[str, int | None] = {s.key: None for s in self.steps}
        self.initial = {}
        if self.scene:
            for name in self.scene.scored_objects():
                try:
                    b = self.geo.body(name)
                except KeyError:
                    continue
                self.initial[name] = (self.geo.d.xpos[b].copy(), self.geo.d.xquat[b].copy())
        self.update(advance=False)

    def get(self):
        return dict(
            t=self.t,
            first=dict(self.first),
            since=dict(self.since),
            initial={k: (a.copy(), b.copy()) for k, (a, b) in self.initial.items()},
        )

    def set(self, state):
        self.t = state["t"]
        self.first, self.since = dict(state["first"]), dict(state["since"])
        self.initial = {k: (a.copy(), b.copy()) for k, (a, b) in state["initial"].items()}

    # ------------------------------------------------------------------ predicates
    def holds(self, s: Step) -> bool:
        g = self.geo
        if s.obj.endswith("*"):
            from dataclasses import replace

            return any(self.holds(replace(s, obj=name)) for name in g.matching(s.obj))
        if s.kind == "native":
            return bool(self.sim.native_success)
        if s.kind == "open":
            j = g.mj.mj_name2id(g.m, g.mj.mjtObj.mjOBJ_JOINT, s.obj)
            q = float(g.d.qpos[g.m.jnt_qposadr[j]])
            q0 = float(self.sim.layout["data_qpos"][g.m.jnt_qposadr[j]])
            return abs(q - q0) >= s.amount
        c = g.com(s.obj)
        if s.kind == "via":
            lo, hi = map(np.asarray, s.region)
            return bool(np.all(c >= lo) and np.all(c <= hi))
        if s.kind not in ("on", "in"):
            raise ValueError(s.kind)
        lin, ang = g.speed(s.obj)
        # Inside a container only translation matters: a skewer or fruit may keep rolling
        # in place against the container walls without leaving it.
        if lin > LIN_SLOW or (s.kind == "on" and ang > ANG_SLOW) or g.touched_by_robot(s.obj):
            return False
        _, half, top = g.footprint(s.target)
        fl = g.local(s.target, c)
        lo, hi = g.aabb(g.geoms(s.obj))
        margin = MARGIN_ON if s.kind == "on" else MARGIN_IN
        if s.kind == "in":
            # The whole object footprint must lie over the container floor.
            corners = [g.local(s.target, (x, y)) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]
            inside = (
                all(
                    abs(p[0]) <= half[0] - margin + 0.03 and abs(p[1]) <= half[1] - margin + 0.03
                    for p in corners
                )
                and abs(fl[0]) <= half[0] - margin
                and abs(fl[1]) <= half[1] - margin
            )
            if not inside or not (top - 0.005 <= c[2] <= top + 0.40) or lo[2] > top + 0.10:
                return False
            if g.receptacle(s.target)[0] is None:
                # body container (cup, tray, tube): walls around it, anything non-robot below
                return bool(g.contacts_of(s.obj) - g.robot_bodies)
            return self._supported_by(s.obj, s.target)
        if abs(fl[0]) > half[0] - margin or abs(fl[1]) > half[1] - margin:
            return False
        # Geom AABBs of rotated meshes are conservative, so test the centre of mass against
        # the surface and require contact with the receptacle (below) for support.
        if not (c[2] >= top - 0.005 and lo[2] <= top + 0.03):
            return False
        if s.half == "left" and fl[1] < HALF_GAP:
            return False
        if s.half == "right" and fl[1] > -HALF_GAP:
            return False
        if s.half == "far" and fl[0] < HALF_GAP:
            return False
        if s.half == "near" and fl[0] > -HALF_GAP:
            return False
        return self._supported_by(s.obj, s.target)

    def _supported_by(self, obj: str, receptacle: str) -> bool:
        """The object touches the receptacle's body (directly or via objects resting on it)."""
        g = self.geo
        support_body = g.support_body(receptacle)
        touching = g.contacts_of(obj)
        if support_body in touching or any(
            int(g.m.body_rootid[b]) == int(g.m.body_rootid[support_body])
            and b not in g.robot_bodies
            for b in touching
        ):
            return True
        # resting on another scored object that rests on the receptacle
        for other in self.initial:
            if other != obj and g.body(other) in touching and support_body in g.contacts_of(other):
                return True
        return False

    def kept(self, name: str) -> bool:
        b = self.geo.body(name)
        p0, q0 = self.initial[name]
        moved = np.linalg.norm(self.geo.d.xpos[b] - p0)
        turned = 1 - abs(float(np.dot(self.geo.d.xquat[b], q0)))
        return moved <= KEEP_TOL and turned < 0.01

    # ------------------------------------------------------------------ log
    def update(self, advance: bool = True):
        if advance:
            self.t += 1
        for s in self.steps:
            ok = self.holds(s)
            if ok and self.first[s.key] is None:
                self.first[s.key] = self.t
            if ok:
                if self.since[s.key] is None:
                    self.since[s.key] = self.t
            else:
                self.since[s.key] = None

    def rubric(self, cond: Condition) -> dict[str, bool]:
        out = {}
        for s in cond.steps:
            if s.final and s.kind != "native":
                since = self.since[s.key]
                out[s.key] = since is not None and self.t - since >= CONFIRM_STEPS
            elif s.kind == "native":
                out[s.key] = bool(self.sim.native_success)
            else:
                out[s.key] = self.first[s.key] is not None
        if cond.ordered:
            times = [self.first[s.key] for s in cond.steps]
            out["order"] = all(t is not None for t in times) and all(
                a < b for a, b in zip(times, times[1:], strict=False)
            )
        for k in cond.keep:
            out[f"keep:{k}"] = self.kept(k)
        return out
