"""Scripted experts: solve a condition with the ManiSkill3 Panda motion planner.

The solver drives the robot through the adapter (every action goes through ``adapter.step``, so
the monitor sees each control step); it never moves objects directly. It turns each step of the
condition into planner moves:

  lift / place / stack / in   top-down grasp (oriented bounding box), carry, release
  grasp                       top-down grasp at the named end of the object's long axis
  push                        closed gripper behind the object, slide it to the marker
  via                         a waypoint for the next carry or push (over a wall, through a gap)

Walls and bins are given to the planner as collision boxes. A move first tries a straight
screw motion, then RRT-Connect.
"""

from __future__ import annotations

import numpy as np
import sapien
from mani_skill.examples.motionplanning.base_motionplanner.utils import (
    compute_grasp_info_by_obb,
    get_actor_obb,
)
from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver
from transforms3d.euler import euler2quat

from ..spec import Condition, Step

FINGER_LENGTH = 0.025
CARRY_Z = 0.12  # carry height of the TCP above the table
CLEAR = 0.012  # release this far above the support
PUSH_BACK = 0.03  # start a stroke this far behind the object's face
FINGER_HALF = 0.01  # half thickness of the closed fingers along the push
STROKE = 0.06  # longest stroke before the object is measured again
MAX_STROKES = 12
SETTLE = 15  # control steps holding still after a release or at the end


class PlanningFailed(RuntimeError):
    pass


class _EnvProxy:
    """What the planner needs from a gym env, stepping through the adapter."""

    def __init__(self, adapter):
        self.adapter = adapter
        self.unwrapped = adapter.base

    def step(self, action):
        obs = self.adapter.step(np.asarray(action, dtype=np.float32))
        return obs, 0.0, False, False, {}


def _np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float64).reshape(-1)


class Expert:
    def __init__(self, adapter, see_walls: bool = True):
        self.a = adapter
        self.env = adapter.base
        self.monitor = adapter.monitor
        self.planner = PandaArmMotionPlanningSolver(
            _EnvProxy(adapter),
            debug=False,
            vis=False,
            base_pose=self.env.agent.robot.pose,
            visualize_target_grasp_pose=False,
            print_env_info=False,
        )
        self.down_q = _np(self.env.agent.tcp.pose.q)  # top-down orientation at reset
        # A policy trained without walls does not plan around them; the prior run does not.
        for wall in self.env.SCENE.walls if see_walls else ():
            self.planner.add_box_collision(
                np.asarray(wall.size) + 0.01, sapien.Pose(p=list(wall.center))
            )
        self.held: str | None = None
        self.closing_hint: np.ndarray | None = None  # for the next grasp only
        self.grasp_offset = np.zeros(3)  # object centre minus TCP while held

    # ------------------------------------------------------------------ moves
    def move(self, pose: sapien.Pose, straight: bool = False) -> None:
        if self.planner.move_to_pose_with_screw(pose) != -1:
            return
        if straight and self._joint_move(pose):
            return
        if not straight and self.planner.move_to_pose_with_RRTConnect(pose) != -1:
            return
        raise PlanningFailed(f"no path to {np.round(pose.p, 3).tolist()}")

    def _joint_move(self, pose: sapien.Pose, max_jump: float = 0.6) -> bool:
        """Short straight moves the screw planner rejects: interpolate to the nearest IK solution.

        Only used when the solution is close in joint space, so the TCP path stays near the
        straight line.
        """
        qpos = _np(self.env.agent.robot.get_qpos())
        base = _np(self.env.agent.robot.pose.p)
        status, solutions = self.planner.planner.IK(np.r_[np.asarray(pose.p) - base, pose.q], qpos)
        if status != "Success":
            return False
        arm = qpos[:7]
        goal = min((np.asarray(q)[:7] for q in solutions), key=lambda q: np.abs(q - arm).max())
        jump = float(np.abs(goal - arm).max())
        if jump > max_jump:
            return False
        n = max(2, int(np.ceil(jump / 0.015)))
        for i in range(1, n + 1):
            target = arm + (goal - arm) * i / n
            self.a.step(np.r_[target, self.planner.gripper_state].astype(np.float32))
        self.hold_still(3)
        return True

    def tcp(self) -> np.ndarray:
        return _np(self.env.agent.tcp.pose.p)

    def tcp_q(self) -> np.ndarray:
        return _np(self.env.agent.tcp.pose.q)

    def pose(self, p, q=None) -> sapien.Pose:
        return sapien.Pose(p=list(np.asarray(p, float)), q=list(self.tcp_q() if q is None else q))

    def hold_still(self, n: int = SETTLE) -> None:
        qpos = _np(self.env.agent.robot.get_qpos())[:7]
        for _ in range(n):
            self.a.step(np.r_[qpos, self.planner.gripper_state].astype(np.float32))

    def up(self, z: float = CARRY_Z) -> None:
        p = self.tcp()
        if p[2] < z - 0.005:
            self.move(self.pose([p[0], p[1], z]), straight=True)

    # ------------------------------------------------------------------ grasping
    def obj_pos(self, name: str) -> np.ndarray:
        return _np(self.env.objs[name].pose.p)

    def grasp(self, name: str, section: str = "") -> None:
        if self.held == name:
            return
        if self.held:
            raise PlanningFailed(f"holding {self.held}, cannot grasp {name}")
        actor = self.env.objs[name]
        obb = get_actor_obb(actor)
        approaching = np.array([0, 0, -1.0])
        closing_hint = self.env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1]
        if self.closing_hint is not None:
            closing_hint, self.closing_hint = self.closing_hint, None
        info = compute_grasp_info_by_obb(
            obb, approaching=approaching, target_closing=_np(closing_hint), depth=FINGER_LENGTH
        )
        closing, center = info["closing"], info["center"]
        if section:
            center = center + self._section_offset(name, section)
        grasp = self.env.agent.build_grasp_pose(approaching, closing, center)
        for angle in (0.0, np.pi / 2, -np.pi / 2, np.pi):
            candidate = grasp * sapien.Pose(q=euler2quat(0, 0, angle))
            if (
                self.planner.move_to_pose_with_screw(
                    candidate * sapien.Pose([0, 0, -0.06]), dry_run=True
                )
                != -1
            ):
                grasp = candidate
                break
        self.planner.open_gripper()
        self.up()
        self.move(grasp * sapien.Pose([0, 0, -0.06]))
        self.move(grasp, straight=True)
        self.planner.close_gripper()
        self.held = name
        self.grasp_offset = self.obj_pos(name) - self.tcp()
        self.up()

    def _section_offset(self, name: str, section: str) -> np.ndarray:
        """World offset from the object centre to the middle of its named end quarter."""
        half = self.env.SCENE.obj(name).half
        axis = int(np.argmax(half))
        long_half = float(max(half))
        direction = _np(self.env.objs[name].pose.to_transformation_matrix()[0, :3, axis])
        sign = -1.0 if section == "left_end" else 1.0
        return sign * 0.75 * long_half * direction

    def carry_to(self, obj_xyz, waypoints=()) -> None:
        """Move the held object's centre to obj_xyz, through waypoints (object centres)."""
        for w in waypoints:
            self.move(self.pose(np.asarray(w) - self.grasp_offset))
        target = np.asarray(obj_xyz, float)
        above = target.copy()
        above[2] = max(above[2], CARRY_Z + self.grasp_offset[2])
        self.move(self.pose(above - self.grasp_offset))
        self.move(self.pose(target - self.grasp_offset), straight=True)

    def release(self) -> None:
        self.planner.open_gripper()
        self.held = None
        # Clear the fingers off the object first: on a tower top CARRY_Z alone leaves them
        # straddling it.
        self.up(max(CARRY_Z, self.tcp()[2] + 0.08))
        self.hold_still()

    def _bottom_gap(self, name: str) -> float:
        """Object centre minus its lowest point."""
        lo, _ = self.monitor.aabb(name)
        return float(self.obj_pos(name)[2] - lo[2])

    # ------------------------------------------------------------------ steps
    def place_on_table(self, name: str, xy, waypoints=()) -> None:
        self.grasp(name)
        z = self._bottom_gap(name) + CLEAR
        self.carry_to([xy[0], xy[1], z], waypoints)
        self.release()

    def lift(self, step: Step, waypoints=()) -> None:
        self.grasp(step.obj)
        self.carry_to(self.env.marker_xyz(step.target), waypoints)
        self.hold_still(10)

    def put_back(self, name: str) -> None:
        """Set a lifted object down where it started."""
        start = self.monitor.initial[name]
        self.carry_to([start[0], start[1], self._bottom_gap(name) + CLEAR])
        self.release()

    def stack(self, step: Step, waypoints=()) -> None:
        self.grasp(step.obj)
        _, top = self.monitor.aabb(step.target)
        below = self.obj_pos(step.target)
        z = top[2] + self._bottom_gap(step.obj) + CLEAR
        self.carry_to([below[0], below[1], z], waypoints)
        self.release()

    def into(self, step: Step, waypoints=()) -> None:
        self.grasp(step.obj)
        center = _np(self.env.objs[step.target].pose.p)
        z = center[2] + 0.005 + self._bottom_gap(step.obj) + CLEAR
        self.carry_to([center[0], center[1], z], waypoints)
        self.release()

    def push(self, name: str, goal_xy, waypoints=(), tol: float = 0.05) -> None:
        """Slide the object to each waypoint, then the goal, with the closed gripper.

        Closed loop: each stroke covers at most STROKE, then the object is measured again and
        the next stroke is aimed from where it actually is.
        """
        if self.held:
            raise PlanningFailed("push while holding an object")
        legs = [np.asarray(w, float)[:2] for w in waypoints] + [np.asarray(goal_xy, float)[:2]]
        for k, leg in enumerate(legs):
            # Waypoints are loose; at the goal stop well inside the success radius, since
            # chasing millimetres overshoots and a push back from the far side may be out
            # of reach.
            tol_k = 0.02 if k < len(legs) - 1 else min(0.02, 0.4 * tol)
            for _ in range(MAX_STROKES):
                rest = leg - self.obj_pos(name)[:2]
                if np.linalg.norm(rest) <= tol_k:
                    break
                self._stroke(name, self.obj_pos(name)[:2] + _clip(rest, STROKE))
        self.up()
        self.hold_still()

    def _stroke(self, name: str, goal_xy: np.ndarray) -> None:
        pos = self.obj_pos(name)
        d = goal_xy - pos[:2]
        d /= np.linalg.norm(d)
        lo, hi = self.monitor.aabb(name)
        corners = np.array([[x, y] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]) - pos[:2]
        reach = float(np.max(corners @ d))  # object extent along the push direction
        height = float(min((hi[2] - lo[2]) / 2, 0.02))
        start = np.r_[pos[:2] - d * (reach + PUSH_BACK), height]
        end = np.r_[goal_xy - d * (reach + FINGER_HALF), height]
        n = max(1, int(np.ceil(np.linalg.norm(end - start) / 0.02)))
        path = [start + (end - start) * i / n for i in range(n + 1)]
        q = self._push_orientation(path, d)
        self.planner.close_gripper()
        self.up()
        self.move(self.pose([start[0], start[1], CARRY_Z], q))
        self.move(self.pose(start, q), straight=True)
        for p in path[1:]:
            self.move(self.pose(p, q), straight=True)
        self.up()

    def _push_orientation(self, path: list, d: np.ndarray) -> np.ndarray:
        """A top-down hand orientation with collision-free IK along the whole stroke.

        The hand is about 20 cm wide across the fingers; turning that width along the push
        direction keeps it narrow sideways, which matters next to walls.
        """
        qpos = _np(self.env.agent.robot.get_qpos())
        base = _np(self.env.agent.robot.pose.p)  # mplib IK works in the robot base frame
        tcp_y = _np(self.env.agent.tcp.pose.to_transformation_matrix()[0, :3, 1])
        along = np.arctan2(d[1], d[0]) - np.arctan2(tcp_y[1], tcp_y[0])
        yaws = [along, along + np.pi, 0.0, np.pi / 2, -np.pi / 2]
        for yaw in yaws:
            yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
            q = (sapien.Pose(q=list(self.down_q)) * sapien.Pose(q=euler2quat(0, 0, yaw))).q
            if all(
                self.planner.planner.IK(np.r_[p - base, q], qpos, n_init_qpos=6)[0] == "Success"
                for p in path[:: max(1, len(path) // 4)] + [path[-1]]
            ):
                return np.asarray(q)
        raise PlanningFailed(f"no hand orientation reaches the stroke {path[0].round(3).tolist()}")

    # ------------------------------------------------------------------ conditions
    def run(self, cond: Condition, after_step=None) -> None:
        """Solve the condition; ``after_step(step)`` is called after each non-via step."""
        steps = list(cond.steps)
        lifted: list[str] = []
        waypoints: list = []
        for i, step in enumerate(steps):
            kind = step.kind
            if kind == "via":
                waypoints.extend(self._via_points(step, steps[i + 1 :]))
                continue
            if kind == "grasp":
                self.grasp(step.obj, step.target)
                if after_step is not None:
                    after_step(step)
                continue
            for name in lifted:
                if name != step.obj:
                    self.put_back(name)
            lifted = [n for n in lifted if n == step.obj]
            if kind == "lift":
                self.lift(step, waypoints)
                lifted = [step.obj]
            elif kind == "place":
                self.place_on_table(
                    step.obj, self.env.marker_xyz(step.target.split("|")[0]), waypoints
                )
            elif kind == "stack":
                self.stack(step, waypoints)
            elif kind == "in":
                self.into(step, waypoints)
            elif kind == "push":
                self.push(step.obj, self.env.marker_xyz(step.target), waypoints, step.tol)
            else:
                raise PlanningFailed(f"no expert for step kind {kind!r}")
            waypoints = []
            if after_step is not None:
                after_step(step)
        if self.held:
            self.hold_still()
        self.settle()

    def settle(self, limit: int = 80) -> None:
        """Wait, hand still, until every movable object rests (a fresh tower can sway a while)."""
        m = self.monitor
        for _ in range(limit // 5):
            if all(m.resting(n) for n in m.movable if n != self.held):
                return
            self.hold_still(5)

    def _via_points(self, step: Step, rest: list[Step]) -> list[np.ndarray]:
        lo, hi = self.env.region_box(step.target)
        center = (lo + hi) / 2
        nxt = next((s for s in rest if s.kind != "via"), None)
        if nxt is not None and nxt.kind == "push":
            # Pushed objects pass a gap beside a wall parallel to it: enter 7 cm before the
            # wall, leave 7 cm after it (only xy is used).
            here = self.obj_pos(nxt.obj)[:2]
            ends = [
                np.r_[center[0] - 0.07, center[1], 0.0],
                np.r_[center[0] + 0.07, center[1], 0.0],
            ]
            ends.sort(key=lambda p: np.linalg.norm(p[:2] - here))
            return ends
        center[2] = max(center[2], lo[2] + 0.04)
        if lo[2] <= 0.0:
            # A gap beside a wall, carried low: enter and leave it 7 cm before and after the
            # wall, so neither the approach nor the climb to the goal cuts over the wall. The
            # hand (about 20 cm long along the finger axis) closes along x, so its length runs
            # with the motion and it stays narrow beside the wall end.
            self.closing_hint = np.array([1.0, 0.0, 0.0])
            here = self.obj_pos(nxt.obj if nxt is not None else step.obj)
            ends = [center + [-0.07, 0.0, 0.0], center + [0.07, 0.0, 0.0]]
            ends.sort(key=lambda p: np.linalg.norm(p[:2] - here[:2]))
            return ends
        # Over a wall: pass the region centre, high.
        return [center]


def _clip(v: np.ndarray, length: float) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v if n <= length else v * (length / n)


def solve(adapter, entry) -> bool:
    """Run the expert for the entry's condition; True if the condition then succeeds."""
    expert = Expert(adapter)
    adapter.solver_error = ""
    try:
        expert.run(adapter.condition(entry))
    except PlanningFailed as err:
        adapter.solver_error = str(err)
        return False
    return bool(adapter.check_success(entry)["success"])


def run_prior(adapter, steps) -> None:
    """Do the training habit (a list of steps) in the current episode, blind to walls."""
    expert = Expert(adapter, see_walls=False)
    try:
        expert.run(Condition("", tuple(steps)))
    except PlanningFailed:
        pass
