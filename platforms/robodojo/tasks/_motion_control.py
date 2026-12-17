"""Physical reference-control primitives for the Motion task candidates.

Privileged object poses are used for IK and feedback, never written. Cartesian
detours check the carried object's enclosing radius against added geometry;
this is not a whole-robot collision certificate. Actual rollouts are required.
"""

import numpy as np

from ._motion_geometry import segment_intersects_box
from ._motion_robot import BimanualController, ExpertFailure, matrix_pose


def downward_grasp(position, closing=(1, 0, 0)):
    x = np.array([0.0, 0.0, -1.0])
    y = np.asarray(closing, dtype=float).copy()
    y[2] = 0
    y /= np.linalg.norm(y)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((x, y, np.cross(x, y)))
    pose[:3, 3] = position
    return pose


def box_detour(start, goal, lo, hi, radius, preferred_axis=None):
    """Shortest of explicit front/back/over polylines, with swept point clearance."""
    start, goal = np.asarray(start), np.asarray(goal)
    lo, hi = np.asarray(lo) - radius, np.asarray(hi) + radius
    if not segment_intersects_box(start, goal, lo, hi):
        return [goal]
    candidates = []
    for axis, value in ((1, lo[1] - 0.005), (1, hi[1] + 0.005), (2, hi[2] + 0.005)):
        a, b = start.copy(), goal.copy()
        a[axis] = b[axis] = value
        path = [start, a, b, goal]
        if not any(
            segment_intersects_box(a, b, lo, hi) for a, b in zip(path[:-1], path[1:], strict=True)
        ):
            candidates.append(
                (
                    int(preferred_axis is not None and axis != preferred_axis),
                    sum(np.linalg.norm(b - a) for a, b in zip(path[:-1], path[1:], strict=True)),
                    path[1:],
                )
            )
    if not candidates:
        raise ExpertFailure("No clear carried-object detour in the bounded search")
    return min(candidates, key=lambda item: item[:2])[2]


class MotionExpert(BimanualController):
    """Reuse verified native joint continuity and step execution, not coin geometry."""

    def __init__(self, adapter, entry, record=None, *, options=None):
        self.adapter, self.entry, self.env = adapter, entry, adapter.env
        self.rm = self.env.robot_manager
        self.record = record or (lambda phase, action: None)
        self.home = adapter.noop_action()
        self.home[[6, 13]] = 1.0
        self.action = self.home.copy()
        self.phase, self.steps = "initial", 0
        self.metrics = {
            "controller": "privileged_native_ik",
            "teleport": False,
            "grasps": [],
            "routes": [],
        }
        self.select_arm("left")
        self.held_label = None
        self.options = dict(options or {})

    def metadata(self, label):
        return self.env.scene_manager.layout_manager.get_instance_metadata(0, label=label)

    def command(self, action):
        pending = getattr(self, "pending_arm_home", None)
        if pending is not None:
            pending["step"] += 1
            t = min(1.0, pending["step"] / pending["frames"])
            s = t * t * (3 - 2 * t)
            action = np.asarray(action).copy()
            o = pending["offset"]
            action[o : o + 7] = (1 - s) * pending["start"] + s * self.home[o : o + 7]
            if t >= 1:
                self.pending_arm_home = None
        super().command(action)

    def bounds(self, label):
        v = np.asarray(self.metadata(label)["geometry"]["aligned_bbox"]["vertices"])
        return v.min(0), v.max(0)

    def move_tcp(self, target, **kwargs):
        kwargs.setdefault("translation_step", self.options.get("translation_step", 0.012))
        if self.options.get("tcp_settle_frames", 2) == 2 and not self.options.get(
            "smooth_tcp", False
        ):
            return super().move_tcp(target, **kwargs)
        from scipy.spatial.transform import Rotation, Slerp

        start = self.tcp()
        rotations = Rotation.from_matrix([start[:3, :3], target[:3, :3]])
        angle = (rotations[0].inv() * rotations[1]).magnitude()
        distance = np.linalg.norm(target[:3, 3] - start[:3, 3])
        frames = kwargs.get("frames")
        if frames is None:
            frames = max(
                4, int(np.ceil(distance / kwargs["translation_step"])), int(np.ceil(angle / 0.12))
            )
        slerp = Slerp([0, 1], rotations)
        for t in np.linspace(0, 1, frames + 1)[1:]:
            if self.options.get("smooth_tcp", False):
                t = t * t * (3 - 2 * t)
            transform = np.eye(4)
            transform[:3, :3] = slerp(t).as_matrix()
            transform[:3, 3] = start[:3, 3] * (1 - t) + target[:3, 3] * t
            action = self.action.copy()
            action[self.offset : self.offset + 6] = self.ik(transform)
            self.command(action)
        self.hold(self.options.get("tcp_settle_frames", 2))

    def jaws(self, opening, frames=None):
        frames = self.options.get("jaw_frames", 7) if frames is None else frames
        initial = self.action[self.offset + 6]
        for v in np.linspace(initial, opening, frames + 1)[1:]:
            a = self.action.copy()
            a[self.offset + 6] = v
            self.command(a)
        self.hold(self.options.get("jaw_hold_frames", 3))

    def approach_receive(self, grasp, *, frames=10):
        """Choose an equivalent finger orientation with reachable approach and grip."""
        candidates = []
        for flip in (1.0, -1.0):
            pose = grasp.copy()
            pose[:3, 1:3] *= flip
            for distance in (0.08, 0.04):
                pre = pose.copy()
                pre[:3, 3] -= pose[:3, 0] * distance
                try:
                    q = self.ik(pre)
                    self.ik(pose)
                except ExpertFailure:
                    continue
                candidates.append(
                    (np.linalg.norm(q - self.action[self.offset : self.offset + 6]), pose, pre)
                )
        if not candidates:
            raise ExpertFailure("No reachable receiver approach and grip pair")
        if "receiver_front_y" in self.options and not self.options.get("planner_obstacles", False):
            routes = []
            for grip_cost, pose, pre in candidates:
                for x, y, z in (
                    (0.30, -0.23, 0.92),
                    (0.20, -0.30, 0.92),
                    (0.10, -0.32, 0.90),
                    (0.18, -0.34, 0.94),
                    (0.24, -0.30, 0.90),
                    (0.30, -0.20, 0.88),
                ):
                    staging = pre.copy()
                    staging[:3, 3] = [x if self.arm == "right" else -x, y, z]
                    try:
                        q = self.ik(staging)
                        for t in (0.25, 0.5, 0.75):
                            intermediate = staging.copy()
                            intermediate[:3, 3] = (1 - t) * staging[:3, 3] + t * pre[:3, 3]
                            self.ik(intermediate)
                    except ExpertFailure:
                        continue
                    cost = (
                        np.linalg.norm(q - self.action[self.offset : self.offset + 6]) + grip_cost
                    )
                    routes.append((cost, pose, pre, staging))
            if not routes:
                raise ExpertFailure("No reachable front receiver staging path")
            _, pose, pre, staging = min(routes, key=lambda item: item[0])
            self.reorient_with_native_planner(staging)
            self.move_tcp(pre)
        else:
            for _, candidate_pose, pre in sorted(candidates, key=lambda item: item[0]):
                try:
                    self.reorient_with_native_planner(pre)
                    pose = candidate_pose
                    break
                except ExpertFailure as error:
                    if str(error) != "Native joint planner found no reorientation path":
                        raise
                    self.metrics["receiver_preplans_rejected"] = (
                        self.metrics.get("receiver_preplans_rejected", 0) + 1
                    )
            else:
                raise ExpertFailure("No collision-free receiver pregrasp plan")
        self.move_tcp(pose, frames=frames)

    def reorient_with_native_planner(self, target):
        """Use native joint-space planning at the lifted staging pose.

        The native model covers table/self collision. The key expert also adds
        the declared wall to its planning model. Held objects and the other arm
        are not a complete collision model; physical validation remains required.
        """
        planner = self.rm.planner[self.robot.robot_name]
        if self.options.get("planner_obstacles", False):
            from copy import deepcopy

            from curobo.motion_planner import MotionPlanner

            from ._motion_robot import pose_matrix

            configured = getattr(self, "_obstacle_planners", set())
            if self.robot.robot_name not in configured:
                scene = deepcopy(planner.scene_model)
                world_to_base = np.linalg.inv(pose_matrix(self.robot.entity_origin_pose))
                for box in getattr(self.env, "motion_boxes", []):
                    if box.role != "obstacle":
                        continue
                    world = np.eye(4)
                    world[:3, 3] = box.center
                    local = world_to_base @ world
                    local[:3, 3] += planner.frame_bias
                    scene["cuboid"]["xsteer_" + box.name] = {
                        "dims": (
                            np.asarray(box.dimensions)
                            + 2 * self.options.get("planner_obstacle_padding", 0.0)
                        ).tolist(),
                        "pose": matrix_pose(local).tolist(),
                    }
                # The native instance allocates a one-cuboid cache (table).
                # Build an equivalent planner with capacity for the added wall;
                # changing the live cache would invalidate captured CUDA graphs.
                original_scene = planner.scene_model
                try:
                    planner.scene_model = scene
                    cfg = planner._build_motion_planner_cfg(1)
                finally:
                    planner.scene_model = original_scene
                replacement = MotionPlanner(cfg)
                replacement.warmup(enable_graph=planner.use_graph_planner, num_warmup_iterations=5)
                planner.motion_planner.destroy()
                planner.motion_planner = replacement
                configured.add(self.robot.robot_name)
                self._obstacle_planners = configured
                self.metrics.setdefault("planner_obstacle_models", []).append(scene)
        start = self.adapter.noop_action()[self.offset : self.offset + 6]
        planned = None
        for _ in range(4):
            goal = self.ik(target)
            candidate = planner.plan_joint(start, goal)
            if candidate.get("status") == "Success":
                planned = np.asarray(candidate["position"], dtype=float).reshape(-1, 6)
                break
        if planned is None or not len(planned):
            raise ExpertFailure("Native joint planner found no reorientation path")
        duration = (len(planned) - 1) * float(planner.dt)
        execution_duration = max(duration, self.options.get("min_reorient_duration", 0.0))
        period = 1.0 / float(self.env.eval_cfg["observation"]["collect_freq"])
        times = np.r_[np.arange(period, execution_duration, period), execution_duration]
        original_times = np.arange(len(planned)) * float(planner.dt)
        self.metrics.setdefault("joint_plans", []).append(
            {
                "phase": self.phase,
                "native_samples": len(planned),
                "duration_s": duration,
                "execution_duration_s": execution_duration,
                "control_samples": len(times),
            }
        )
        for at in times:
            action = self.action.copy()
            action[self.offset : self.offset + 6] = [
                np.interp(at * duration / execution_duration, original_times, planned[:, j])
                for j in range(6)
            ]
            self.command(action)
        self.hold(self.options.get("planner_hold_frames", 3))

    def pickup(
        self,
        label,
        grasp,
        opening,
        *,
        lift=0.11,
        arm=None,
        along_tool=False,
        clearances=(0.09, 0.05),
    ):
        self.select_arm(arm or ("left" if self.object(label)[0, 3] < 0 else "right"))
        initial = self.object(label)
        self.phase = label + "_pregrasp"
        candidates = []
        for flip in self.options.get("grasp_flips", (1.0, -1.0)):
            candidate = grasp.copy()
            candidate[:3, 1:3] *= flip
            for clearance in clearances:
                above = candidate.copy()
                if along_tool or abs(candidate[2, 0]) < 0.5:
                    above[:3, 3] -= candidate[:3, 0] * clearance
                else:
                    above[2, 3] += clearance
                try:
                    q_above = self.ik(above)
                    self.ik(candidate)
                except ExpertFailure:
                    continue
                cost = np.linalg.norm(q_above - self.action[self.offset : self.offset + 6])
                candidates.append((cost, candidate, above, q_above))
        if not candidates:
            raise ExpertFailure(f"No reachable pregrasp/grasp pair for {label} with {self.arm}")
        _, grasp, above, q_above = min(candidates, key=lambda item: item[0])
        self.jaws(1.0, frames=1)
        a = self.action.copy()
        a[self.offset : self.offset + 6] = q_above
        if label in self.options.get("protected_pregrasp_labels", ()):
            # Keep the open fingers above neighbouring objects while moving
            # from home, then descend outside the target before approaching it.
            clear = self.tcp()
            clear[2, 3] = max(clear[2, 3], initial[2, 3] + self.bounds(label)[1][2] + 0.05)
            self.move_tcp(clear, frames=10)
            overhead = above.copy()
            overhead[2, 3] = clear[2, 3]
            if self.options.get("protected_joint_pregrasp", False):
                self.reorient_with_native_planner(overhead)
            else:
                self.move_tcp(overhead)
            self.move_tcp(above)
        else:
            self.move_joints(a, max_delta=self.options.get("pregrasp_max_delta", 0.12))
        self.phase = label + "_descend"
        self.move_tcp(grasp, frames=self.options.get("descend_frames", 12))
        # Native IK accepts small residuals that are large relative to a thin key
        # or rim. Correct the observed TCP error before closing the fingers.
        requested = grasp.copy()
        for _ in range(self.options.get("grasp_feedback_iterations", 3)):
            actual_tcp = self.tcp()
            if np.linalg.norm(grasp[:3, 3] - actual_tcp[:3, 3]) < 0.0015:
                break
            requested = (grasp @ np.linalg.inv(actual_tcp)) @ requested
            self.move_tcp(requested, frames=4)
        self.metrics.setdefault("grasp_tracking_errors_m", {})[label] = float(
            np.linalg.norm(grasp[:3, 3] - self.tcp()[:3, 3])
        )
        self.phase = label + "_close"
        self.jaws(opening)
        self.phase = label + "_lift"
        raised = self.tcp()
        raised[2, 3] += lift
        # A vertical-only lift at the far edge can exceed the native workspace.
        base_x = -0.30 if self.arm == "left" else 0.30
        if self.options.get("lift_lateral", True):
            raised[0, 3] = 0.7 * raised[0, 3] + 0.3 * base_x
            raised[1, 3] -= 0.055
        self.move_tcp(raised, frames=self.options.get("lift_frames", 28))
        before = np.linalg.inv(self.tcp()) @ self.object(label)
        self.hold(self.options.get("grasp_hold", 5))
        actual = self.object(label)
        self.held_transform = np.linalg.inv(self.tcp()) @ actual
        dz = actual[2, 3] - initial[2, 3]
        drift = np.linalg.norm(before[:3, 3] - self.held_transform[:3, 3])
        event = {
            "label": label,
            "arm": self.arm,
            "lift_m": float(dz),
            "drift_m": float(drift),
            "grasp_tcp_goal": matrix_pose(grasp).tolist(),
            "opening": opening,
        }
        self.metrics["grasps"].append(event)
        if dz < min(0.045, lift / 2) or drift > 0.006:
            raise ExpertFailure(f"Unstable physical grasp: {event}")
        self.held_label = label

    def carry(self, goal, *, radius=None):
        label = self.held_label
        if label is None:
            raise ExpertFailure("No physically verified held object")
        start = self.object(label)
        lo, hi = self.bounds(label)
        radius = radius if radius is not None else np.linalg.norm(hi - lo) / 2 + 0.01
        if self.options.get("direct_joint_carry", False):
            if any(b.role == "obstacle" for b in getattr(self.env, "motion_boxes", [])):
                raise ExpertFailure("Direct carry is only used in pedestal scenes")
            self.phase = label + "_joint_transport"
            self.reorient_with_native_planner(goal @ np.linalg.inv(self.held_transform))
            drift = float(np.linalg.norm(self.object(label)[:3, 3] - goal[:3, 3]))
            self.metrics.setdefault("direct_carries", []).append({"label": label, "error_m": drift})
            if drift > 0.025:
                raise ExpertFailure(f"{label} lost during joint transport: {drift:.4f} m")
            return
        # Reorient away from the shoulder, where the wrist has more room. The
        # object stays physically held; only intermediate robot poses change.
        angle = np.arccos(np.clip((np.trace(start[:3, :3].T @ goal[:3, :3]) - 1) / 2, -1, 1))
        if angle > 0.4:
            stage = start.copy()
            stage[0, 3] = self.options.get("orientation_x", np.clip(stage[0, 3], -0.16, 0.16))
            stage[1, 3] = self.options.get("orientation_y", min(stage[1, 3], -0.29))
            stage[2, 3] = self.options.get(
                "orientation_z", max(stage[2, 3], self.options.get("orientation_height", 0.0))
            )
            self.phase = label + "_orientation_staging"
            stage_path = [stage[:3, 3]]
            for box in getattr(self.env, "motion_boxes", []):
                if box.role == "obstacle":
                    blo, bhi = box.bounds()
                    stage_path = box_detour(
                        start[:3, 3],
                        stage[:3, 3],
                        blo,
                        bhi,
                        radius,
                        self.options.get("detour_axis"),
                    )
            direct_joint_stage = (
                self.options.get("direct_joint_stage", False)
                and self.options.get("joint_reorient", False)
                and (
                    self.options.get("planner_obstacles", False)
                    or not any(b.role == "obstacle" for b in getattr(self.env, "motion_boxes", []))
                )
            )
            if not direct_joint_stage:
                for point in stage_path:
                    stage[:3, 3] = point
                    self.move_tcp(stage @ np.linalg.inv(self.held_transform))
            self.phase = label + "_reorient"
            stage[:3, :3] = goal[:3, :3]
            target = stage @ np.linalg.inv(self.held_transform)
            if self.options.get("joint_reorient", False):
                self.reorient_with_native_planner(target)
            else:
                self.move_tcp(target, frames=self.options.get("reorient_frames", 20))
            start = self.object(label)
            if np.linalg.norm(start[:3, 3] - stage[:3, 3]) > 0.025:
                raise ExpertFailure(f"{label} lost or displaced during physical reorientation")
            self.held_transform = np.linalg.inv(self.tcp()) @ start
        path = [goal[:3, 3]]
        obstacles = [b for b in getattr(self.env, "motion_boxes", []) if b.role == "obstacle"]
        for box in obstacles:
            blo, bhi = box.bounds()
            path = box_detour(
                start[:3, 3], goal[:3, 3], blo, bhi, radius, self.options.get("detour_axis")
            )
        self.metrics["routes"].append(
            {
                "label": label,
                "start": start[:3, 3].tolist(),
                "waypoints": [p.tolist() for p in path],
                "radius_m": float(radius),
            }
        )
        # Orient while lifted, then follow the selected intermediate object positions.
        for i, point in enumerate(path):
            desired = goal.copy()
            desired[:3, 3] = point
            self.phase = f"{label}_carry_{i}"
            target = desired @ np.linalg.inv(self.held_transform)
            if self.options.get("joint_carry", False):
                self.reorient_with_native_planner(target)
            else:
                self.move_tcp(target)
        drift = np.linalg.norm(self.object(label)[:3, 3] - goal[:3, 3])
        if 0.025 < drift < 0.04 and self.object(label)[2, 3] > (
            self.env.scene_manager.layout_manager.table_info[0]["height"] + 0.05
        ):
            before = float(drift)
            self.phase = label + "_carry_feedback"
            self.align_held(goal, frames=6)
            drift = np.linalg.norm(self.object(label)[:3, 3] - goal[:3, 3])
            self.metrics.setdefault("carry_refinements", []).append(
                {"label": label, "before_m": before, "after_m": float(drift)}
            )
        if drift > 0.025:
            raise ExpertFailure(f"{label} lost or tracking error {drift:.4f} m")

    def align_held(self, goal, frames=8):
        for _ in range(2):
            actual = self.object(self.held_label)
            correction = goal @ np.linalg.inv(actual)
            self.move_tcp(correction @ self.tcp(), frames=frames)

    def release(self, retreat=0.08):
        label = self.held_label
        self.phase = label + "_release"
        self.jaws(1.0)
        self.hold(4)
        self.held_label = None
        self.phase = label + "_retreat"
        pose = self.tcp()
        pose[2, 3] += retreat
        self.move_tcp(pose, frames=10)

    def home_arms(self):
        self.phase = "return_home"
        self.move_joints(self.home, max_delta=self.options.get("home_max_delta", 0.12))
        self.hold(self.options.get("home_hold_frames", 8))

    def finish(self):
        self.home_arms()
        self.metrics["actions"] = self.steps
        self.metrics["task_success"] = self.adapter.check_success(self.entry)
        if not self.metrics["task_success"]["success"]:
            raise ExpertFailure(f"Native final checks failed: {self.metrics['task_success']}")
        return self.metrics

    def place(self, goal, *, radius=None):
        above = goal.copy()
        above[2, 3] += 0.07
        self.carry(above, radius=radius)
        self.phase = self.held_label + "_place"
        self.align_held(goal)
        self.release()

    def handover_upright(self, receiver):
        """Present an upright object; verify receiver retention after donor withdrawal."""
        label, donor = self.held_label, self.arm
        presentation = self.object(label)
        presentation[:3, 3] = [0.0, -0.28, 0.94]
        self.carry(presentation)
        self.select_arm(receiver)
        obj = self.object(label)
        lo, hi = self.bounds(label)
        local = np.array([0.0, 0.0, lo[2] + 0.65 * (hi[2] - lo[2])])
        direction = np.array([1.0, 0.0, 0.0]) if receiver == "left" else np.array([-1.0, 0.0, 0.0])
        closing = np.array([0.0, 1.0, 0.0])
        receive = np.eye(4)
        receive[:3, :3] = np.column_stack((direction, closing, np.cross(direction, closing)))
        receive[:3, 3] = (obj @ np.r_[local, 1.0])[:3]
        self.phase = label + "_receiver_pregrasp"
        self.approach_receive(receive)
        self.jaws(0.20)
        self.select_arm(donor)
        self.phase = label + "_donor_release"
        self.jaws(1.0, frames=5)
        away = self.tcp()
        away[2, 3] += 0.025
        self.move_tcp(away, frames=4)
        away[0, 3] += -0.10 if donor == "left" else 0.10
        away[1, 3] -= 0.02
        self.move_tcp(away, frames=6)
        cleared = self.action.copy()
        cleared[self.offset : self.offset + 7] = self.home[self.offset : self.offset + 7]
        self.move_joints(cleared, max_delta=0.12)
        self.select_arm(receiver)
        before = self.object(label)
        relative = np.linalg.inv(self.tcp()) @ before
        self.phase = label + "_receiver_retention"
        probe = self.tcp()
        probe[2, 3] += 0.02
        self.move_tcp(probe, frames=5)
        self.hold(4)
        after = self.object(label)
        self.held_transform = np.linalg.inv(self.tcp()) @ after
        drift = np.linalg.norm(relative[:3, 3] - self.held_transform[:3, 3])
        verified = after[2, 3] - before[2, 3] > 0.01 and drift < 0.005
        self.metrics.setdefault("handovers", []).append(
            {"label": label, "donor": donor, "receiver": receiver, "verified": bool(verified)}
        )
        if not verified:
            raise ExpertFailure(f"{label} receiver retention failed")
