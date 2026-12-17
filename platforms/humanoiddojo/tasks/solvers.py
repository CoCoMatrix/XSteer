"""check_task solvers: construct a goal state directly in the simulator (docs/specs/tasks.md §2).

Objects are moved through their free joints onto the official receptacle geoms (the same
TOPS/BASES geoms the official scorer uses), the robot keeps holding its settled standing
command, and physics runs until the official 1 s confirmation window has passed. This
shows the success predicate can be met and that A/B conditions differ; it does not show the
robot can do it (Pilot measures that with real policies).

Official tasks whose verdict needs the robot itself (holding an object in the hands,
walking through a door, scanning) are solved by replaying the official demonstrations
open-loop from the entry's seeded layout (tools/replay_demos.py explains why the original
demo initial states are not recoverable).
"""

from __future__ import annotations

import numpy as np

from .monitor import HALF_GAP, MARGIN_ON  # noqa: E402

SETTLE_AFTER_MOVE = 20  # control steps after each teleport
HOLD_STEPS = 150  # 1 s confirmation window (50 steps) plus margin for settling transients
OFFICIAL_HOLD = 150  # official rules re-anchor pose stability on any >5 mm drift


def hold(adapter, steps: int) -> None:
    for _ in range(steps):
        adapter.advance(adapter.noop_action())


def settle(adapter, obj: str, steps: int = SETTLE_AFTER_MOVE) -> None:
    """Let a teleported object come to rest, damping it on alternate steps (pans, skewers and
    fruit otherwise keep rocking on rims and curved bottoms long past the confirmation window)."""
    for i in range(steps):
        adapter.advance(adapter.noop_action())
        if i % 2 == 0 and i < steps - 4:
            adapter._damp([obj])


def _quat_upright_yaw(q):
    """Keep only the yaw of a wxyz quaternion."""
    w, x, y, z = q
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def teleport(
    adapter, obj: str, receptacle: str, fl=(0.0, 0.0), upright=False, lift: float = 0.004
) -> None:
    """Put ``obj`` on the receptacle geom at footprint offset fl = (forward, left)."""
    import mujoco as mj

    sim = adapter.sim
    geo = adapter.monitor.geo
    m, d = sim.env.model, sim.env.data
    j = geo.free_joint(obj)
    qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
    if upright:
        d.qpos[qa + 3 : qa + 7] = _quat_upright_yaw(d.qpos[qa + 3 : qa + 7])
    mj.mj_forward(m, d)
    _, half, top = geo.footprint(receptacle)
    g, _ = geo.receptacle(receptacle)
    if g is None:  # body container (cup, tray, dustpan): drop in from just above its rim
        top = float(geo.aabb(geo.geoms(receptacle))[1][2]) + 0.01
    fl = np.clip(np.asarray(fl, dtype=float), -half, half)
    target_xy = geo.world(receptacle, fl)
    lo, hi = geo.aabb(geo.geoms(obj))
    d.qpos[qa : qa + 2] += target_xy - (lo[:2] + hi[:2]) / 2
    d.qpos[qa + 2] += (top + lift) - lo[2]
    d.qvel[va : va + 6] = 0
    mj.mj_forward(m, d)


def lay_flat(adapter, obj: str) -> None:
    """Rotate so the object's shortest body-frame extent is vertical (boxes, bottles in baskets)."""
    sim = adapter.sim
    geo = adapter.monitor.geo
    m, d = sim.env.model, sim.env.data
    b = geo.body(obj)
    lo, hi = _body_extent(m, geo, obj)
    k = int(np.argmin(hi - lo))
    axis = d.xmat[b].reshape(3, 3)[:, k]
    if axis[2] < 0:
        axis = -axis
    _rotate_to_z(m, d, geo, obj, axis)


def _body_extent(m, geo, obj):
    import mujoco as mj

    los, his = [], []
    for gid in geo.geoms(obj):
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, np.asarray(m.geom_quat[gid]))
        mat = mat.reshape(3, 3)
        c = m.geom_pos[gid] + mat @ m.geom_aabb[gid, :3]
        e = np.abs(mat) @ m.geom_aabb[gid, 3:]
        los.append(c - e)
        his.append(c + e)
    return np.min(los, axis=0), np.max(his, axis=0)


def _rotate_to_z(m, d, geo, obj, axis) -> None:
    import mujoco as mj

    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    z = np.array([0.0, 0.0, 1.0])
    rot_axis = np.cross(axis, z)
    s, c = np.linalg.norm(rot_axis), float(axis @ z)
    if s < 1e-6:
        return
    angle = np.arctan2(s, c)
    dq = np.r_[np.cos(angle / 2), np.sin(angle / 2) * rot_axis / s]
    j = geo.free_joint(obj)
    qa = m.jnt_qposadr[j]
    out = np.empty(4)
    mj.mju_mulQuat(out, dq, d.qpos[qa + 3 : qa + 7].copy())
    d.qpos[qa + 3 : qa + 7] = out / np.linalg.norm(out)
    mj.mj_forward(m, d)


def free_spot(adapter, obj: str, receptacle: str, base, room) -> np.ndarray:
    """Footprint offset near ``base`` whose disc is clear of other free bodies on the surface."""
    geo = adapter.monitor.geo
    m, d = geo.m, geo.d
    lo, hi = geo.aabb(geo.geoms(obj))
    radius = float(np.max(hi[:2] - lo[:2]) / 2)
    _, _, top = geo.footprint(receptacle)
    me = geo.body(obj)
    others = []
    for b in range(m.nbody):
        j = m.body_jntadr[b]
        if j < 0 or m.jnt_type[j] != 0 or b == me or b in geo.robot_bodies:
            continue
        p = d.xpos[b]
        if abs(p[2] - top) < 0.5:
            gs = geo.geoms(m.body(b).name)
            olo, ohi = geo.aabb(gs) if gs else (p, p)
            others.append((geo.local(receptacle, p), float(np.max(ohi[:2] - olo[:2]) / 2)))
    base = np.asarray(base, float)
    best, best_cost = np.clip(base, -room, room), None
    for dx in np.linspace(-1, 1, 9):
        for dy in np.linspace(-1, 1, 9):
            cand = np.clip(base + np.array([dx, dy]) * 0.3, -room, room)
            clear = min((np.linalg.norm(cand - q) - r - radius for q, r in others), default=1.0)
            cost = np.linalg.norm(cand - base) - 3 * min(clear, 0.05)
            if clear > 0.03 and (best_cost is None or cost < best_cost):
                best, best_cost = cand, cost
    return best


def stand_up(adapter, obj: str) -> None:
    """Rotate a skewer-like body so its long axis is vertical, grip end (site) up."""
    import mujoco as mj

    sim = adapter.sim
    geo = adapter.monitor.geo
    m, d = sim.env.model, sim.env.data
    b = geo.body(obj)
    # Long axis in the body frame from the collision geoms' extents; the end farther from
    # the centre of mass (the bare bamboo stick) points up.
    los, his = [], []
    for gid in geo.geoms(obj):
        R = np.asarray(m.geom_quat[gid])
        mat = np.empty(9)
        mj.mju_quat2Mat(mat, R)
        mat = mat.reshape(3, 3)
        c = m.geom_pos[gid] + mat @ m.geom_aabb[gid, :3]
        e = np.abs(mat) @ m.geom_aabb[gid, 3:]
        los.append(c - e)
        his.append(c + e)
    lo, hi = np.min(los, axis=0), np.max(his, axis=0)
    k = int(np.argmax(hi - lo))
    ipos = m.body_ipos[b]
    sign = 1.0 if (hi[k] - ipos[k]) >= (ipos[k] - lo[k]) else -1.0
    axis = d.xmat[b].reshape(3, 3)[:, k] * sign
    _rotate_to_z(m, d, geo, obj, axis)


def through(adapter, obj: str, region) -> None:
    """Carry ``obj`` through a via region (two control ticks inside it)."""
    import mujoco as mj

    sim = adapter.sim
    geo = adapter.monitor.geo
    m, d = sim.env.model, sim.env.data
    j = geo.free_joint(obj)
    qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
    lo, hi = map(np.asarray, region)
    centre = (lo + hi) / 2
    saved = d.qpos[qa : qa + 7].copy()
    d.qpos[qa : qa + 3] += centre - geo.com(obj)
    d.qvel[va : va + 6] = 0
    gravity = m.opt.gravity.copy()
    m.opt.gravity[:] = 0  # hold the object in the air for the two ticks
    mj.mj_forward(m, d)
    adapter.monitor.update(advance=False)
    m.opt.gravity[:] = gravity
    d.qpos[qa : qa + 7] = saved
    d.qvel[va : va + 6] = 0
    mj.mj_forward(m, d)


def _spread(index: int) -> tuple[float, float]:
    """Footprint offsets for several objects put on one receptacle (clipped to its room)."""
    return [(0.0, 0.0), (0.0, 0.14), (0.0, -0.14), (0.12, 0.0), (-0.12, 0.0)][index % 5]


HALF_OFFSET = {
    "left": (0.0, 0.22),
    "right": (0.0, -0.22),
    "near": (-0.18, 0.0),
    "far": (0.18, 0.0),
    "": (0.0, 0.0),
}


def solve_condition(adapter, entry) -> None:
    """Satisfy every step of the entry's condition, in order, by moving objects."""
    cond = adapter.condition(entry)
    used: dict[str, int] = {}
    for attempt in range(3):
        for step in cond.steps:
            if step.kind == "via":
                through(adapter, step.obj, step.region)
            elif step.kind in ("on", "in"):
                k = used.get(step.target, 0)
                used[step.target] = k + 1
                geo = adapter.monitor.geo
                obj = step.obj
                if obj.endswith("*"):  # category step: move the first member of the category
                    obj = geo.matching(obj)[0]
                _, half, _ = geo.footprint(step.target)
                # cup / paper tube: a body container (no floor geom of its own) under 20 cm wide
                narrow = (
                    step.kind == "in"
                    and geo.receptacle(step.target)[0] is None
                    and float(half.min()) < 0.10
                )
                if narrow:
                    stand_up(adapter, obj)
                lo, hi = geo.aabb(geo.geoms(obj))
                obj_half = float(np.max(hi[:2] - lo[:2]) / 2)
                room = np.maximum(half - obj_half - 0.02, 0.0)
                base = np.zeros(2)
                if float(half.max()) > 0.6 and not step.half:
                    # large surface (counter): put it down beside where it is now
                    base = geo.local(step.target, geo.com(obj)) + np.array([0.0, 0.15])
                    room = half - obj_half - 0.02
                if step.half:
                    axis, sign = {"left": (1, 1), "right": (1, -1), "near": (0, -1), "far": (0, 1)}[
                        step.half
                    ]
                    # the monitor tests the centre of mass, so an object wider than the half
                    # may overhang the middle; keep its centre clearly past the midline
                    need = HALF_GAP + 0.03
                    room = room.copy()
                    room[axis] = max(room[axis], min(need, half[axis] - MARGIN_ON - 0.01))
                    base[axis] = sign * min(max(half[axis] / 2, need), room[axis])
                jitter = np.array(_spread(k)) * (1 if step.half == "" else 0.3)
                jitter = jitter + 0.03 * attempt * np.array([1.0, -1.0])
                if step.kind == "in" and not narrow and geo.receptacle(step.target)[0] is not None:
                    blo, bhi = _body_extent(geo.m, geo, obj)
                    if float(np.max(bhi - blo)) > 0.12:  # boxes/bottles: lay them in the basket
                        lay_flat(adapter, obj)
                        lo, hi = geo.aabb(geo.geoms(obj))
                        obj_half = float(np.max(hi[:2] - lo[:2]) / 2)
                        room = np.maximum(half - obj_half - 0.02, 0.0)
                target = np.clip(base + jitter, -room, room) if not narrow else np.zeros(2)
                if step.kind == "on":
                    target = free_spot(adapter, obj, step.target, target, room)
                    if step.half:  # free_spot must not drift across the midline
                        target[axis] = sign * max(sign * target[axis], abs(base[axis]))
                teleport(
                    adapter,
                    obj,
                    step.target,
                    target,
                    upright=False,
                    lift=0.004 if not narrow else 0.01,
                )
                settle(adapter, obj, 3 * SETTLE_AFTER_MOVE)
            elif step.kind == "native":
                solve_official(adapter, entry)
            else:
                raise ValueError(f"no solver for step kind {step.kind}")
        hold(adapter, HOLD_STEPS)
        if adapter.check_success(entry)["success"]:
            return
        used.clear()


# ---------------------------------------------------------------------- official tasks
def _region_world(adapter, dest: str):
    """Centre (world xy) of an official placement region, if the task defines one."""
    sim = adapter.sim
    phys = sim.monitor.phys
    if phys is None:
        return None
    try:
        lo, hi = phys.region(dest)
    except Exception:
        return None
    if lo is None:
        return None
    b = phys.body(dest)
    centre = sim.env.data.xpos[b] + sim.env.data.xmat[b].reshape(3, 3) @ ((lo + hi) / 2)
    return centre


def solve_official(adapter, entry) -> None:
    """Construct the official goal for a Standard entry (see scenes.OFFICIAL goal kinds)."""
    from ..scenes import OFFICIAL

    off = OFFICIAL[adapter.sim.public_task]
    kind = off.goal
    sim = adapter.sim
    if kind == "replay":
        return solve_by_replay(adapter, entry)
    names = off.objects
    if kind in ("in", "on"):
        obj, dest = names
        centre = _region_world(adapter, dest)
        geo = adapter.monitor.geo
        fl = (0.0, 0.0) if centre is None else geo.local(dest, centre)
        if kind == "in":
            blo, bhi = _body_extent(geo.m, geo, obj)
            if float(np.max(bhi - blo)) > 0.12:
                lay_flat(adapter, obj)
        else:
            _, half, _ = geo.footprint(dest)
            lo, hi = geo.aabb(geo.geoms(obj))
            room = np.maximum(half - float(np.max(hi[:2] - lo[:2]) / 2) - 0.02, 0.0)
            fl = free_spot(adapter, obj, dest, np.asarray(fl, float), room)
        for attempt in range(3):
            teleport(adapter, obj, dest, np.asarray(fl) + 0.03 * attempt, upright=False)
            hold(adapter, SETTLE_AFTER_MOVE + OFFICIAL_HOLD)
            if sim.native_success:
                return
        return
    if kind == "upright":  # soap dispenser on its initial support
        import mujoco as mj

        obj = names[0]
        geo = adapter.monitor.geo
        j = geo.free_joint(obj)
        m, d = sim.env.model, sim.env.data
        qa = m.jnt_qposadr[j]
        d.qpos[qa + 3 : qa + 7] = _quat_upright_yaw(d.qpos[qa + 3 : qa + 7])
        lo, _ = geo.aabb(geo.geoms(obj))
        d.qpos[qa + 2] += 0.08
        mj.mj_forward(m, d)
        hold(adapter, SETTLE_AFTER_MOVE + HOLD_STEPS)
        return
    if kind == "open":  # hinge door to 1.1 rad
        import mujoco as mj

        m, d = sim.env.model, sim.env.data
        jname = names[0] + "_joint"
        j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, jname)
        lo, hi = m.jnt_range[j]
        q0 = d.qpos[m.jnt_qposadr[j]]
        target = q0 + 1.1 if hi - q0 >= 1.1 else q0 - 1.1
        d.qpos[m.jnt_qposadr[j]] = target
        d.qvel[m.jnt_dofadr[j]] = 0
        mj.mj_forward(m, d)
        hold(adapter, SETTLE_AFTER_MOVE + HOLD_STEPS)
        return
    if kind == "push":  # wheeled carrier to the official push goal (xy), heading kept
        import mujoco as mj

        obj = names[0]
        goal = sim.monitor.phys.rule["bindings"]["goal_geometry_reference"]["push"][obj]
        geo = adapter.monitor.geo
        m, d = sim.env.model, sim.env.data
        j = geo.free_joint(obj)
        qa, va = m.jnt_qposadr[j], m.jnt_dofadr[j]
        d.qpos[qa : qa + 2] += np.asarray(goal["position_xy"]) - geo.com(obj)[:2]
        d.qvel[va : va + 6] = 0
        mj.mj_forward(m, d)
        hold(adapter, SETTLE_AFTER_MOVE + HOLD_STEPS)
        return
    if kind == "erase":
        env = sim.env
        env.whiteboard.erased[:] = True
        for gid in env.whiteboard.geoms:
            env.model.geom_rgba[gid, 3] = 0
        hold(adapter, 5)
        return
    if kind == "bin_on_desk":  # H10: doll in toy bin, toy bin on the desk
        doll, binn, desk = names
        teleport(adapter, binn, desk, (0.0, 0.0), upright=False)
        hold(adapter, SETTLE_AFTER_MOVE)
        teleport(adapter, doll, binn, (0.0, 0.0), upright=False, lift=0.01)
        hold(adapter, SETTLE_AFTER_MOVE + HOLD_STEPS)
        return
    raise ValueError(f"no official goal constructor {kind}")


def solve_by_replay(adapter, entry, max_demos: int = 12) -> None:
    """Replay official demos from this seed's layout until one succeeds (native verdict)."""
    from .. import runtime

    sim = adapter.sim
    z = np.load(runtime.HOME / f"data/npz/{sim.public_task}.npz")
    seed = adapter.seed
    start = adapter.get_state()
    n = len([k for k in z.files if k.startswith("action_")])
    for k in range(max_demos):
        ep = (seed + k) % n
        if k:
            adapter.set_state(start)
        actions = z[f"action_{ep:02d}"]
        for a in actions:
            adapter.advance(a)
            if sim.native_success:
                break
        if sim.native_success:
            adapter.replayed_demo = ep
            hold(adapter, 5)
            return
    adapter.replayed_demo = None


def solve(adapter, entry) -> None:
    if entry.task in adapter.official_tasks:
        solve_official(adapter, entry)
    else:
        solve_condition(adapter, entry)
