"""Scripted solvers for check_task.

``teleport`` moves objects straight to each step's goal pose (tasks.md allows solving by editing
the simulator state) and lets physics settle, so it proves that the success check can be met and
tells the conditions apart; robot feasibility is measured later with real policies. Steps that
score the hand (reach, via "tcp") are solved by servoing the arm through absolute TCP targets.
"""

from __future__ import annotations

import numpy as np
import torch

from ..spec import Step
from .scene_env import _quat_from_euler_deg

SETTLE = 15  # control steps after a placement
DROP_SETTLE = 25  # after dropping into a container
SERVO_STEP = 0.02  # m per control step along a servo path
SERVO_TOL = 0.01


def _np(x):
    return x.detach().cpu().numpy().astype(np.float64).reshape(-1)


def _settle(adapter, steps):
    for _ in range(steps):
        adapter.step(adapter.noop_action())


def teleport(adapter, name: str, xyz, steps: int = SETTLE) -> None:
    ent = adapter.env.entities[name]
    obj = adapter.scene.obj(name)
    quat = obj.quat or _quat_from_euler_deg(obj.euler)
    ent.set_pos(torch.tensor(np.asarray(xyz, dtype=np.float32)))
    ent.set_quat(torch.tensor(quat, dtype=torch.float32))
    ent.zero_all_dofs_velocity()
    _settle(adapter, steps)


def _bottom_z(adapter, name, support_top):
    return support_top + adapter.env.bottom_offset[name] + 0.003


def _top(adapter, name):
    """Footprint of a support, as the monitor judges it (mat collider, pan basin)."""
    return adapter.monitor._support_aabb(name)


def servo(adapter, target, tol: float = SERVO_TOL, max_extra: int = 60) -> None:
    """Drive the TCP to ``target`` along a straight line."""
    target = np.asarray(target, dtype=np.float64)
    start = _np(adapter.env.robot.get_obs()["gripper"]["tcp_pos"])
    n = max(1, int(np.ceil(np.linalg.norm(target - start) / SERVO_STEP)))
    action = adapter.noop_action()
    for i in range(1, n + 1):
        point = start + (target - start) * i / n
        action[:3] = point - adapter._origin_tcp
        action[3:7] = (1.0, 0.0, 0.0, 0.0)
        adapter.step(action)
    for _ in range(max_extra):
        tcp = _np(adapter.env.robot.get_obs()["gripper"]["tcp_pos"])
        if np.linalg.norm(tcp - target) <= tol:
            return
        adapter.step(action)


def _region_center(adapter, name):
    lo, hi = (t.numpy().astype(np.float64) for t in adapter.env.region(name))
    return lo, hi, (lo + hi) / 2


def _do(adapter, step: Step, waypoints) -> None:
    env, mon = adapter.env, adapter.monitor
    kind = step.kind
    if kind == "reach" or (kind == "via" and step.obj == "tcp"):
        for point in waypoints.get(step.key, ()):
            servo(adapter, point)
        if kind == "via":
            servo(adapter, _region_center(adapter, step.target)[2])
            return
        if step.target in env.marker_pos:
            servo(adapter, env.marker_pos[step.target].numpy())
        else:
            lo, hi = _top(adapter, step.target)
            # Hover just above the top: touching from above, not pushing.
            servo(adapter, [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2] + 0.03])
        return
    if kind == "via":
        lo, hi, center = _region_center(adapter, step.target)
        z = _bottom_z(adapter, step.obj, adapter.scene.obj(step.obj).z)
        if not lo[2] <= z <= hi[2]:
            z = center[2]
        start = _np(env.entities[step.obj].get_pos())
        teleport(adapter, step.obj, [center[0], center[1], z], steps=1)
        # Passing through is enough; put it back so it does not fall onto an obstacle.
        teleport(adapter, step.obj, start + np.array([0, 0, 0.003]))
        return
    if kind == "lift":
        start = mon.initial[step.obj]
        teleport(adapter, step.obj, env.marker_pos[step.target].numpy(), steps=1)
        teleport(adapter, step.obj, start + np.array([0, 0, 0.003]))
        return
    if kind in ("place", "push"):
        target = step.target.split("|")[0]
        marker = env.marker_pos[target].numpy()
        support = adapter.scene.marker(target).support_z
        z = _bottom_z(adapter, step.obj, support)
        if kind == "push":
            z = min(z, _np(env.entities[step.obj].get_pos())[2] + 0.003)
        teleport(adapter, step.obj, [marker[0], marker[1], z])
        return
    if kind == "stack":
        below = _np(env.entities[step.target].get_pos())
        size = adapter.scene.obj(step.obj).size
        teleport(adapter, step.obj, below + np.array([0, 0, size + 0.003]))
        return
    lo, hi = _top(adapter, step.target)
    x, y = _free_spot(adapter, step.obj, lo, hi)
    if kind == "on":
        teleport(adapter, step.obj, [x, y, _bottom_z(adapter, step.obj, hi[2])])
        return
    if kind == "in":
        teleport(
            adapter, step.obj, [x, y, _bottom_z(adapter, step.obj, hi[2]) + 0.01], steps=DROP_SETTLE
        )
        return
    raise ValueError(f"no solver for step kind {kind!r}")


def _free_spot(adapter, obj, lo, hi):
    """A point of the support's footprint away from the other loose objects already on it."""
    cx, cy = (lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2
    rx, ry = (hi[0] - lo[0]) / 4, (hi[1] - lo[1]) / 4
    others = [
        _np(adapter.env.entities[o.name].get_pos())[:2]
        for o in adapter.scene.objects
        if not o.fixed and o.name != obj
    ]
    candidates = [(cx, cy), (cx - rx, cy), (cx + rx, cy), (cx, cy - ry), (cx, cy + ry)]
    if not others:
        return candidates[0]
    return max(candidates, key=lambda c: min(np.hypot(c[0] - p[0], c[1] - p[1]) for p in others))


def solve(adapter, entry) -> None:
    scene = adapter.scene
    cond = scene.conditions[entry.task_kwargs["condition"]]
    waypoints = scene.waypoints.get(entry.task_kwargs["condition"], {})
    for step in cond.steps:
        _do(adapter, step, waypoints)
    settle_until_rest(adapter, cond)


def settle_until_rest(adapter, cond, max_steps: int = 60) -> None:
    """Hold still until the objects the condition moves are at rest (a dropped fruit bounces)."""
    names = {s.obj for s in cond.steps if s.obj != "tcp"}
    _settle(adapter, 5)
    for _ in range(max_steps):
        if all(adapter.monitor.resting(n) for n in names):
            return
        _settle(adapter, 1)
