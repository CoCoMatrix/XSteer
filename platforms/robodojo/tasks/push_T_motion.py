"""Mother task: official push_T.
Change: add one fixed static obstacle; preserve all native object poses.
Success: the unchanged official completion condition. Physical expert is privileged.
"""

import numpy as np

from platforms.robodojo.tasks._motion_control import MotionExpert, downward_grasp
from platforms.robodojo.tasks._motion_robot import ExpertFailure
from platforms.robodojo.tasks._motion_scene import MotionSceneMixin, positive_metres


def t_push_contact(direction, center=(-0.005, 0.0)):
    """Ray contact through native T/00000's support center, including its concavity.

    Dimensions come from the pinned original collision mesh, not its enclosing box.
    The crossbar occupies x=[-.04,-.02], y=[-.03,.03]; stem y=[-.01,.01].
    """
    direction = np.asarray(direction, float)
    direction /= np.linalg.norm(direction)
    origin = np.asarray(center, float) - 0.2 * direction
    hits = []
    for lo, hi in (([-0.04, -0.03], [-0.02, 0.03]), ([-0.02, -0.01], [0.04, 0.01])):
        enter, leave = 0.0, np.inf
        for axis in range(2):
            if abs(direction[axis]) < 1e-9:
                if not lo[axis] <= origin[axis] <= hi[axis]:
                    leave = -1.0
                    break
            else:
                a, b = sorted(
                    (
                        (lo[axis] - origin[axis]) / direction[axis],
                        (hi[axis] - origin[axis]) / direction[axis],
                    )
                )
                enter, leave = max(enter, a), min(leave, b)
        if enter <= leave:
            hits.append(origin + enter * direction)
    if not hits:
        raise ExpertFailure("No contact with the native T silhouette")
    return min(hits, key=lambda p: np.linalg.norm(p - origin))


class PushTExpert(MotionExpert):
    def precise_contact(self, point, direction):
        """Top-down open gripper: only the leading finger contacts the planar T."""
        direction = np.r_[np.asarray(direction, float), 0.0]
        direction /= np.linalg.norm(direction)
        candidates = []
        for closing in (direction, -direction):
            pose = downward_grasp(np.asarray(point) - direction * 0.054, closing)
            above = pose.copy()
            above[2, 3] += 0.055
            try:
                self.ik(pose)
                q = self.ik(above)
            except ExpertFailure:
                continue
            candidates.append((np.linalg.norm(q - self.action[:6]), pose, q))
        if not candidates:
            raise ExpertFailure("No reachable single-finger planar contact")
        _, pose, q = min(candidates, key=lambda item: item[0])
        action = self.action.copy()
        action[:6], action[6] = q, 1.0
        self.move_joints(action, max_delta=0.18)
        self.move_tcp(pose, frames=5)
        return pose

    def approach_contact(self, point, direction=None):
        candidates = []
        closings = ((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0))
        if direction is not None:
            d = np.r_[direction, 0.0]
            closings = (d, -d)
            # One fully open finger leads the push. The other stays behind the
            # contact, avoiding a two-finger wrench on the T's concave outline.
            point = point - d * 0.054
        for closing in closings:
            pose = downward_grasp(point, closing)
            above = pose.copy()
            above[2, 3] += 0.07
            try:
                q = self.ik(above)
                self.ik(pose)
            except ExpertFailure:
                continue
            candidates.append((np.linalg.norm(q - self.action[:6]), pose, q))
        if not candidates:
            raise ExpertFailure("No reachable planar-push contact pose")
        _, pose, q = min(candidates, key=lambda item: item[0])
        action = self.action.copy()
        action[:6] = q
        self.move_joints(action, max_delta=0.14)
        self.move_tcp(pose, frames=7)
        return pose

    def push_towards(self, target, phase):
        self.select_arm("left")
        self.phase = phase
        obj = self.object("t")
        delta = np.asarray(target[:2]) - obj[:2, 3]
        distance = np.linalg.norm(delta)
        if distance < 0.004:
            return
        direction = delta / distance
        local_direction = obj[:2, :2].T @ direction
        boundary = t_push_contact(local_direction, self.push_center)
        contact = (obj @ [*boundary, 0.0, 1.0])[:3]
        contact[:2] -= direction * 0.009
        single = self.options.get("single_finger", False)
        precise = self.options.get("precise_pusher", False) and phase == "push_final_alignment"
        opening = 1.0 if single or precise else 0.08
        if abs(self.action[self.offset + 6] - opening) > 0.01:
            self.jaws(opening, frames=2)
        self.phase = phase + "_precontact"
        pose = (
            self.precise_contact(contact + [0, 0, 0.006], direction)
            if precise
            else self.approach_contact(contact + [0, 0, 0.013], direction if single else None)
        )
        self.phase = phase + "_slide"
        if phase != "push_final_alignment":
            end = pose.copy()
            end[:2, 3] += direction * (min(distance, self.options.get("max_push", 0.16)) + 0.006)
            self.move_tcp(end, translation_step=0.006)
            retreat = self.tcp()
            retreat[2, 3] += 0.07
            self.move_tcp(retreat, frames=6)
            return
        self._fine_translation_started = True
        distance = np.linalg.norm(np.asarray(target[:2]) - self.object("t")[:2, 3])
        travel = 0.0
        limit = min(distance, self.options.get("max_push", 0.16)) + 0.018
        while travel < limit:
            delta = np.asarray(target[:2]) - self.object("t")[:2, 3]
            remaining = float(np.linalg.norm(delta))
            if remaining < 0.003:
                break
            direction = delta / remaining
            increment = min(0.004 if remaining > 0.015 else 0.0015, limit - travel)
            pose = self.tcp()
            pose[:2, 3] += direction * increment
            action = self.action.copy()
            action[:6] = self.ik(pose)
            self.command(action)
            travel += increment
        self.hold(2)
        retreat = self.tcp()
        retreat[2, 3] += 0.07
        self.move_tcp(retreat, frames=6)

    def solve(self):
        self.options.setdefault("precise_pusher", True)
        start, target = self.object("t"), self.object("target_t")
        self._fine_translation_started = False
        from platforms.robodojo.adapter import as_numpy

        lm = self.env.scene_manager.layout_manager
        rigid = lm.get_scene_object(0, lm.get_instance_name(env_idx=0, label="t"))
        self.push_center = as_numpy(rigid.get_com()[0]).reshape(-1)[:2]
        self.metrics["native_center_of_mass_xy"] = self.push_center.tolist()
        path = [target[:2, 3]]
        boxes = [b for b in getattr(self.env, "motion_boxes", []) if b.role == "obstacle"]
        if boxes:
            lo, hi = boxes[0].bounds()
            # Explicit planar route; no lifting over the obstacle.
            y = lo[1] - 0.065
            path = [np.array([start[0, 3], y]), np.array([target[0, 3], y]), target[:2, 3]]
        self.metrics["planar_waypoints"] = [p.tolist() for p in path]
        for i, point in enumerate(path):
            for _ in range(8):
                tolerance = 0.02 if i < len(path) - 1 else 0.012
                if np.linalg.norm(self.object("t")[:2, 3] - point) < tolerance:
                    break
                before = self.object("t")[:2, 3].copy()
                self.push_towards(point, f"push_route_{i}")
                if np.linalg.norm(self.object("t")[:2, 3] - before) < 0.001:
                    break
        # Alternate translation and rotation: a contact push can change both.
        # Leave enough native budget to withdraw and return home.
        for _ in range(10):
            if self.steps > self.env.step_lim - 40:
                break
            actual = self.object("t")
            yaw = np.arctan2(actual[1, 0], actual[0, 0])
            goal_yaw = np.arctan2(target[1, 0], target[0, 0])
            error = np.arctan2(np.sin(goal_yaw - yaw), np.cos(goal_yaw - yaw))
            if abs(error) < np.deg2rad(6):
                if np.linalg.norm(actual[:2, 3] - target[:2, 3]) < 0.005:
                    break
                self.push_towards(target[:2, 3], "push_final_alignment")
                continue
            self.phase = "push_rotate"
            radial = actual[:2, 0] * 0.030
            tangent = np.sign(error) * np.array([-radial[1], radial[0]]) / 0.030
            p = actual[:3, 3].copy()
            p[:2] += radial - tangent * 0.016
            precise = self.options.get("precise_pusher", False)
            pose = (
                self.precise_contact(p + [0, 0, 0.006], tangent)
                if precise
                else self.approach_contact(
                    p + [0, 0, 0.013], tangent if self.options.get("single_finger", False) else None
                )
            )
            if abs(error) > np.deg2rad(15):
                stroke = min(0.030, abs(error) * 0.030 + 0.006)
                if (
                    self._fine_translation_started
                    and abs(error) < np.deg2rad(45)
                    and np.linalg.norm(actual[:2, 3] - target[:2, 3]) < 0.06
                ):
                    stroke = min(0.040, abs(error) * 0.045 + 0.006)
                pose[:2, 3] += tangent * stroke
                self.move_tcp(pose, frames=8)
            for _ in range(16 if abs(error) <= np.deg2rad(15) else 0):
                actual = self.object("t")
                yaw = np.arctan2(actual[1, 0], actual[0, 0])
                residual = np.arctan2(np.sin(goal_yaw - yaw), np.cos(goal_yaw - yaw))
                if abs(residual) < np.deg2rad(4) or residual * error < 0:
                    break
                pose = self.tcp()
                pose[:2, 3] += tangent * 0.002
                action = self.action.copy()
                action[:6] = self.ik(pose)
                self.command(action)
            pose = self.tcp()
            pose[2, 3] += 0.07
            self.move_tcp(pose, frames=6)
        return self.finish()


def solve(adapter, entry):
    """Run real robot actions; never set object poses or reward flags."""

    result = PushTExpert(adapter, entry).solve()
    if not adapter.check_success(entry)["success"]:
        raise RuntimeError(f"Physical push_T_motion solver failed: {result}")
    return result


def __getattr__(name):
    """Load the native subclass on demand, after Isaac AppLauncher starts.

    RoboDojo's task registry obtains it with getattr(module, task_name).
    Geometry, diagnostics and the physical expert remain importable on CPU.
    """
    if name != "push_T_motion":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from task.RoboDojo.tasks.push_T import push_T

    class push_T_motion(MotionSceneMixin, push_T):
        """Mother: push_T. Change: add one fixed static obstacle; preserve all native object poses.
        Success: inherited native reward, with original budget and robot settings.
        """

        mother_task = "push_T"
        xsteer_task_name = "push_T_motion"
        motion_prompt = (
            "Push the T-shaped block to align it precisely with the gray T-shaped "
            "pad, while avoiding the obstacle."
        )
        raised_labels = ()
        obstacle_xy = (-0.2644, -0.1555)
        obstacle_anchors = ("t", "target_t")

        def __init__(
            self,
            config,
            app,
            *,
            obstacle_length=0.04,
            obstacle_width=0.07,
            obstacle_height=0.06,
            **kwargs,
        ):
            self.obstacle_length = positive_metres(obstacle_length, "obstacle_length")
            self.obstacle_width = positive_metres(obstacle_width, "obstacle_width")
            self.obstacle_height = positive_metres(obstacle_height, "obstacle_height")
            if "obstacle_enabled" in kwargs:
                raise ValueError(
                    "Motion tasks always include their scene modification; "
                    "obstacle_enabled is unsupported"
                )
            super().__init__(config, app, **kwargs)

    globals()[name] = push_T_motion
    return push_T_motion
