"""Scripted solver for check_task.

``solve`` teleports each step's object to a pose that satisfies the step and lets physics
settle with the arm held still (tasks.md allows solving by editing the simulator state). It
proves that the success check can be met and that the conditions of a group are told apart;
whether a robot can do it is measured later with real policies.
"""

from __future__ import annotations

import torch

from ..spec import Step

SETTLE = 30  # control steps after each placement
OFFSET = 0.10  # m between the placed object and the reference edge for relation steps
DIRECTION = {"left": (0, 1), "right": (0, -1), "front": (-1, 0), "behind": (1, 0)}


def _bbox(adapter, name):
    from robolab.core.world.world_state import get_world

    corners, centroid = get_world(adapter.env).get_bbox(name)
    return corners[0], centroid[0]  # env-local, (8, 3) and (3,)


def _settle(adapter, steps=SETTLE):
    for _ in range(steps):
        adapter.step(adapter.noop_action())


def _target_xyz(adapter, step: Step, half: float, attempt: int, slot: int = 0):
    tc, tcen = _bbox(adapter, step.target)
    jitter = [(0, 0), (0.012, 0), (-0.012, 0), (0, 0.012), (0, -0.012), (0.02, 0.02)][attempt % 6]
    if slot:  # later objects into the same container: spread across its floor
        sx = float(tc[:, 0].max() - tc[:, 0].min()) / 4
        sy = float(tc[:, 1].max() - tc[:, 1].min()) / 4
        jitter = (
            jitter[0] + (sx, -sx, sx, -sx)[slot % 4],
            jitter[1] + (sy, -sy, -sy, sy)[slot % 4],
        )
    if step.kind in ("in", "on"):
        x, y = float(tcen[0]) + jitter[0], float(tcen[1]) + jitter[1]
        if step.kind == "in":  # drop into the cavity rather than onto the rim
            depth = float(tc[:, 2].max() - tc[:, 2].min())
            z = float(tc[:, 2].min()) + half + 0.02 + depth * (0.3 if attempt < 3 else 0.6)
        else:
            z = float(tc[:, 2].max()) + half + 0.015
    elif step.kind in DIRECTION:
        dx, dy = DIRECTION[step.kind]
        ext = float(max(tc[:, 0].max() - tc[:, 0].min(), tc[:, 1].max() - tc[:, 1].min())) / 2
        d = ext + OFFSET + 0.02 * attempt
        x, y = float(tcen[0]) + dx * d, float(tcen[1]) + dy * d
        z = adapter.table_top + half + 0.01
    elif step.kind == "out":
        x, y = adapter.free_spot(step.obj)
        z = adapter.table_top + half + 0.01
    else:
        raise ValueError(step.kind)
    (x0, x1), (y0, y1) = adapter.table_xy(margin=0.06)
    return min(max(x, x0), x1), min(max(y, y0), y1), z


def _yaw(quat_wxyz, angle):
    import math

    c, s = math.cos(angle / 2), math.sin(angle / 2)
    w1, x1, y1, z1 = c, 0.0, 0.0, s  # rotation about world z, applied first
    w2, x2, y2, z2 = (float(v) for v in quat_wxyz)
    return torch.tensor(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def place(adapter, step: Step, attempts: int = 6, slot: int = 0) -> bool:
    from .monitor import holds

    env = adapter.env
    obj = env.scene[step.obj]
    start = obj.data.root_pose_w.clone()
    for attempt in range(attempts):
        pose = start.clone()
        if attempt >= 3:
            pose[0, 3:] = _yaw(start[0, 3:], 1.5708).to(pose.device)
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=pose.device))
        env.sim.forward()
        env.scene.update(dt=0.0)
        corners, ocen = _bbox(adapter, step.obj)
        half = float((corners[:, 2].max() - corners[:, 2].min()) / 2)
        x, y, z = _target_xyz(adapter, step, half, attempt, slot)
        delta = torch.tensor([x, y, z], device=pose.device) - ocen.to(pose.device)
        pose[0, :3] = pose[0, :3] + delta
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=pose.device))
        _settle(adapter)
        if holds(env, step):
            return True
    return False


def solve(adapter, entry) -> None:
    cond = adapter.condition(entry)
    used: dict[str, int] = {}
    for step in cond.steps:
        slot = used.get(step.target, 0)
        used[step.target] = slot + 1
        place(adapter, step, slot=slot)
