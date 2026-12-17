"""Script Imitate demonstrations: the DROID Franka performs a condition in a re-laid-out scene.

For every Instruct condition whose split maps to an Imitate split, this builds the scene (the
same joint-position env the evaluation uses; a damped-least-squares IK step per control step
turns flange targets into joint targets), moves the objects to a different layout (demo seed:
positions jittered, relations kept), runs a scripted top-down pick-and-place for each step, and
keeps the episode only if the condition's rubric then holds. While the gripper is closed the
object is held kinematically at its grasp offset (a scripted-demo convenience: thin and curved
objects slip out of a purely geometric grasp); it is released above the target and falls under
physics, so the final state is a physical one. The rubric is checked (every step, no forbidden
goal, order). It writes
<out>/<entry_id>.mp4 (over-shoulder camera) and <out>/<entry_id>.json.

Usage: python -m platforms.robolab.tools.make_demos --out DIR [--entry ID ...]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from platforms.robolab import runtime

DEMO_SEED = 1000  # never a test seed (tests use seed 0)
JITTER = 0.025  # m, per-object layout change for the demo
FINGER = 0.148  # base flange -> fingertip contact height, measured in the sim
CAMERA = "over_shoulder_left_camera"
IMITATE_OF = {
    "spatial": "imitate_target",
    "rebind": "imitate_target",
    "composition": "imitate_sequence",
}


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ]
    )


def qrot(q, v):
    """Rotate vector v by unit quaternion q (wxyz)."""
    w, x, y, z = q
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def zrot(a):
    return np.array([math.cos(a / 2), 0, 0, math.sin(a / 2)])


class Demo:
    def __init__(self, task):
        import torch

        from platforms.robolab.objects import SCENE_OBJECTS
        from platforms.robolab.tasks.scene_env import make_env

        self.torch = torch
        self.env, _ = make_env(task)
        robot = self.env.scene["robot"]
        self.arm = [robot.data.joint_names.index(f"panda_joint{i}") for i in range(1, 8)]
        self.body = robot.data.body_names.index("base_link")
        self.jac_body = self.body - 1 if robot.is_fixed_base else self.body
        lim = robot.data.soft_joint_pos_limits[0, self.arm].cpu().numpy()
        self.lo, self.hi = lim[:, 0] + 0.05, lim[:, 1] - 0.05
        self.home = robot.data.default_joint_pos[0, self.arm].cpu().numpy().copy()
        self.objects = list(SCENE_OBJECTS[task.removeprefix("robolab_") + ".usda"])
        self.dev = self.env.device
        self.frames = []
        self.held = None  # (name, rel_pos, rel_quat) while carrying
        # env.reset() does not restore this scene; keep a settled snapshot and restore it
        self.env.reset(seed=DEMO_SEED)
        self.home_robot()
        self.settle_objects(40, record=False)
        self.snapshot = self.env.scene.get_state(is_relative=True)

    def restore(self):
        import copy

        self.env.scene.reset_to(copy.deepcopy(self.snapshot), is_relative=True)
        self.home_robot()
        self.held = None

    # ---------------------------------------------------------------- helpers
    def bbox(self, name):
        from robolab.core.world.world_state import get_world

        c, cen = get_world(self.env).get_bbox(name)
        return c[0].cpu().numpy(), cen[0].cpu().numpy()

    def ee(self):
        robot = self.env.scene["robot"]
        i = robot.data.body_names.index("base_link")
        p = (robot.data.body_pos_w[0, i] - robot.data.root_pos_w[0]).cpu().numpy()
        from robolab.core.utils.isaaclab_compat import quat_isaaclab_to_wxyz

        q = quat_isaaclab_to_wxyz(robot.data.body_quat_w[0, i]).cpu().numpy().astype(np.float64)
        return p, q / np.linalg.norm(q)

    def root(self):
        robot = self.env.scene["robot"]
        return (robot.data.root_pos_w[0] - self.env.scene.env_origins[0]).cpu().numpy()

    def ik(self, pos_root, quat, damping=0.05, max_dq=0.08):
        """One damped-least-squares step from the current joints toward a flange pose."""
        robot = self.env.scene["robot"]
        p, q = self.ee()
        e_pos = np.asarray(pos_root) - p
        qt = np.asarray(quat, dtype=np.float64)
        qe = qmul(qt, np.array([q[0], -q[1], -q[2], -q[3]]))
        if qe[0] < 0:
            qe = -qe
        e_rot = 2.0 * qe[1:]
        err = np.concatenate([e_pos, e_rot])
        J = robot.root_physx_view.get_jacobians()[0, self.jac_body, :, self.arm].cpu().numpy()
        pinv = J.T @ np.linalg.inv(J @ J.T + (damping**2) * np.eye(6))
        cur = robot.data.joint_pos[0, self.arm].cpu().numpy()
        # null-space pull toward the home posture keeps the elbow up and away from limits
        dq = pinv @ err + (np.eye(7) - pinv @ J) @ (0.1 * (self.home - cur))
        dq = np.clip(dq, -max_dq, max_dq)
        return np.clip(cur + dq, self.lo, self.hi)

    def home_robot(self):
        torch = self.torch
        robot = self.env.scene["robot"]
        robot.write_joint_state_to_sim(
            robot.data.default_joint_pos.clone(), torch.zeros_like(robot.data.default_joint_vel)
        )
        self.env.scene.write_data_to_sim()
        self.env.sim.forward()
        self.env.scene.update(dt=0.0)

    def _carry(self):
        torch = self.torch
        name, rp, rq = self.held
        fp, fq = self.ee()
        fp = fp + self.root()
        pos = fp + qrot(fq, rp)
        quat = qmul(fq, rq)
        obj = self.env.scene[name]
        o = self.env.scene.env_origins[0].cpu().numpy()
        pose = torch.tensor([[*(pos + o), *quat]], dtype=torch.float32, device=self.dev)
        obj.write_root_pose_to_sim(pose)
        obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.dev))

    def grab(self, name):
        obj = self.env.scene[name]
        o = self.env.scene.env_origins[0].cpu().numpy()
        op = obj.data.root_pos_w[0].cpu().numpy() - o
        oq = obj.data.root_quat_w[0].cpu().numpy().astype(np.float64)
        fp, fq = self.ee()
        fp = fp + self.root()
        self.held = (name, qrot(qconj(fq), op - fp), qmul(qconj(fq), oq))

    def act(self, pos_root, quat, grip, record=True):
        if self.held is not None:
            self._carry()
        joints = self.ik(pos_root, quat)
        a = self.torch.tensor([[*joints, float(grip)]], dtype=self.torch.float32, device=self.dev)
        obs = self.env.step(a)[0]
        if record:
            img = obs["image_obs"][CAMERA][0, ::2, ::2].detach().cpu().numpy().astype(np.uint8)
            self.frames.append(img)  # 640x360 keeps a long demo well under 1 GB

    def move(self, target_local, quat, grip, speed=0.012, hold=6):
        """Straight-line move of the flange to an env-local point, then hold."""
        start, _ = self.ee()
        goal = np.asarray(target_local) - self.root()
        n = max(2, int(np.linalg.norm(goal - start) / speed))
        for t in np.linspace(0, 1, n)[1:]:
            s = 0.5 - 0.5 * math.cos(math.pi * t)
            self.act(start + (goal - start) * s, quat, grip)
        for _ in range(hold):
            self.act(goal, quat, grip)

    def settle_objects(self, steps=40, record=False):
        p, q = self.ee()
        for _ in range(steps):
            self.act(p, q, 0, record=record)

    # ---------------------------------------------------------------- layout
    def relayout(self, rng):
        torch = self.torch
        for name in self.objects:
            obj = self.env.scene[name]
            pose = obj.data.root_pose_w.clone()
            d = rng.uniform(-JITTER, JITTER, size=2)
            pose[0, 0] += float(d[0])
            pose[0, 1] += float(d[1])
            pose[0, 2] += 0.005
            obj.write_root_pose_to_sim(pose)
            obj.write_root_velocity_to_sim(torch.zeros((1, 6), device=self.dev))
        self.env.sim.forward()
        self.env.scene.update(dt=0.0)
        self.settle_objects()

    # ---------------------------------------------------------------- skills
    def pick(self, name, down, yaw):
        c, cen = self.bbox(name)
        obj = self.env.scene[name]
        o = self.env.scene.env_origins[0].cpu().numpy()
        root = obj.data.root_pos_w[0].cpu().numpy() - o
        # grasp over the body origin when it lies inside the box (curved objects: the box
        # centre can be empty space), else over the box centre
        inside = all(c[:, k].min() <= root[k] <= c[:, k].max() for k in (0, 1))
        gx, gy = (root[0], root[1]) if inside else (cen[0], cen[1])
        top = float(c[:, 2].max())
        h = top - float(c[:, 2].min())
        q = qmul(zrot(yaw), down)
        grasp_z = top - min(0.03, max(0.01, h * 0.4)) + FINGER
        above = [gx, gy, max(grasp_z + 0.12, top + FINGER + 0.10)]
        self.move(above, q, 0)
        self.move([gx, gy, grasp_z], q, 0, speed=0.007, hold=4)
        for _ in range(10):
            self.act(self.ee()[0], q, 1)
        self.grab(name)
        z0 = float(obj.data.root_pos_w[0, 2])
        self.move([gx, gy, above[2] + 0.04], q, 1, speed=0.008)
        return float(obj.data.root_pos_w[0, 2]) - z0 > 0.05, q

    def place(self, step, q, view):
        from platforms.robolab.tasks.solvers import _target_xyz

        c, cen = self.bbox(step.obj)
        h = float(c[:, 2].max() - c[:, 2].min())
        x, y, _ = _target_xyz(view, step, h / 2, 0, view.slot)
        flange = self.ee()[0] + self.root()
        # carry the object so its box centre lands on (x, y)
        dx, dy = x - cen[0], y - cen[1]
        bottom_off = float(flange[2]) - float(c[:, 2].min())
        tc, _ = self.bbox(step.target)
        if step.kind == "in":
            clear = float(tc[:, 2].min()) + 0.6 * float(tc[:, 2].max() - tc[:, 2].min()) + 0.02
        elif step.kind == "on":
            clear = float(tc[:, 2].max()) + 0.02
        else:
            clear = view.table_top + 0.015
        drop = clear + bottom_off
        travel = max(float(flange[2]), float(tc[:, 2].max()) + bottom_off + 0.06, drop + 0.06)
        fx, fy = float(flange[0]) + dx, float(flange[1]) + dy
        self.move([flange[0], flange[1], travel], q, 1, speed=0.012, hold=2)
        self.move([fx, fy, travel], q, 1, speed=0.012, hold=4)
        self.move([fx, fy, drop], q, 1, speed=0.007, hold=4)
        self.held = None
        for _ in range(10):
            self.act(self.ee()[0], q, 0)
        self.move([fx, fy, travel + 0.04], q, 0, speed=0.01)


class _AdapterView:
    """The bits of RoboLabAdapter that solvers._target_xyz reads."""

    def __init__(self, demo):
        self.env = demo.env
        self.objects = demo.objects
        self.slot = 0

    @property
    def table_top(self):
        from platforms.robolab.adapter import RoboLabAdapter

        return RoboLabAdapter.table_top.fget(self)

    def table_xy(self, margin=0.0):
        from platforms.robolab.adapter import RoboLabAdapter

        return RoboLabAdapter.table_xy(self, margin)

    def free_spot(self, name):
        from platforms.robolab.adapter import RoboLabAdapter

        return RoboLabAdapter.free_spot(self, name)


def run_condition(demo, cond, rng):
    from platforms.robolab.tasks.monitor import Monitor

    demo.restore()
    demo.frames = []
    demo.settle_objects(10)
    demo.relayout(rng)
    home_p, down = demo.ee()
    home = home_p + demo.root()
    mon = Monitor(demo.env)
    mon.reset([*cond.steps, *cond.forbid])
    view = _AdapterView(demo)
    demo.held = None
    used = {}
    for _ in range(8):
        demo.act(home_p, down, 0)
    for step in cond.steps:
        view.slot = used.get(step.target, 0)
        used[step.target] = view.slot + 1
        c, _ = demo.bbox(step.obj)
        ex, ey = np.ptp(c[:, 0]), np.ptp(c[:, 1])
        base = 0.0 if ex <= ey else math.pi / 2
        ok = False
        for yaw in (base, base + math.pi / 2):
            ok, q = demo.pick(step.obj, down, yaw)
            if ok:
                break
            demo.move(home, down, 0)
        if not ok:
            return False, f"could not lift {step.obj}"
        demo.place(step, q, view)
        for _ in range(20):
            demo.act(demo.ee()[0], q, 0)
            mon.update()
    demo.move(home, down, 0)
    for _ in range(25):
        demo.act(home_p, down, 0)
        mon.update()
    rub = mon.rubric(cond)
    return all(rub.values()), json.dumps(rub)


def write_video(frames, path, fps=15):
    import imageio.v2 as iio

    iio.mimwrite(path, frames[::1], fps=fps, quality=7, macro_block_size=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--entry", nargs="*")
    ap.add_argument("--tries", type=int, default=3)
    args = ap.parse_args()
    runtime.app()
    from platforms.robolab.scenes import SCENES
    from xsteer.suite_builder import collect_entries

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    entries = [e for e in collect_entries("robolab") if e.split.value in IMITATE_OF]
    if args.entry:
        entries = [e for e in entries if e.entry_id in set(args.entry)]
    entries.sort(key=lambda e: e.task)
    demo, summary = None, {}
    for e in entries:
        if (out / f"{e.entry_id}.json").exists():
            summary[e.entry_id] = json.loads((out / f"{e.entry_id}.json").read_text())["ok"]
            continue
        if demo is None or demo.task != e.task:
            if demo is not None:
                demo.env.close()
            demo = Demo(e.task)
            demo.task = e.task
        cond = SCENES[e.task_kwargs["group"]].conditions[e.task_kwargs["condition"]]
        ok, why = False, ""
        for t in range(args.tries):
            rng = np.random.default_rng(DEMO_SEED + t)
            try:
                ok, why = run_condition(demo, cond, rng)
            except Exception as ex:  # noqa: BLE001
                ok, why = False, repr(ex)
            print(f"[demo] {e.entry_id} try {t}: {ok} {why}", flush=True)
            if ok:
                write_video(demo.frames, out / f"{e.entry_id}.mp4")
                break
        meta = {
            "entry_id": e.entry_id,
            "ok": ok,
            "why": why,
            "demo_seed": DEMO_SEED + t,
            "frames": len(demo.frames),
            "camera": CAMERA,
        }
        (out / f"{e.entry_id}.json").write_text(json.dumps(meta, indent=1))
        summary[e.entry_id] = ok
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("[demo] done", sum(summary.values()), "/", len(summary), flush=True)


if __name__ == "__main__":
    main()
