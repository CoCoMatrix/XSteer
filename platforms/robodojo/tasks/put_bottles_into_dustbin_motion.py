"""Mother: put_bottles_into_dustbin. Change: raised starts and grasp-height instruction.
Success: native disposal/home AND measured first stable pickups at the requested half.
Original bottle identities, lying/upright orientations, bin and physics are preserved.
"""

from copy import deepcopy

import numpy as np

from platforms.robodojo.tasks._motion_control import MotionExpert, downward_grasp
from platforms.robodojo.tasks._motion_robot import ExpertFailure
from platforms.robodojo.tasks._motion_scene import MotionSceneMixin, positive_metres


def grasp_half(fraction):
    """Object-local height; exclude the bottom/cap and ambiguous middle band."""
    if 0.10 <= fraction <= 0.45:
        return "lower"
    if 0.55 <= fraction <= 0.85:
        return "upper"
    return None


class GraspHistory:
    """Latch the first stable lifted grasp, never overwrite a wrong first pickup.

    Samples are geometry-based evidence, not a finger force/contact sensor.
    The task supplies measured TCP, object pose, jaw state and lift, every sim step.
    """

    def __init__(self, labels, required_samples):
        self.labels = tuple(labels)
        self.required_samples = int(required_samples)
        self.pending = {}
        self.events = {}

    def update(self, samples):
        for label in self.labels:
            if label in self.events:
                continue
            sample = samples.get(label)
            if sample is None:
                self.pending.pop(label, None)
                continue
            arm, local, fraction = sample
            old = self.pending.get(label)
            stable = (
                old is not None
                and old["arm"] == arm
                and (np.linalg.norm(np.asarray(local) - old["anchor"]) <= 0.003)
            )
            count = old["count"] + 1 if stable else 1
            anchor = old["anchor"] if stable else list(local)
            self.pending[label] = {"arm": arm, "anchor": anchor, "count": count}
            if count >= self.required_samples:
                self.events[label] = {
                    "arm": arm,
                    "local_tcp": list(local),
                    "height_fraction": float(fraction),
                    "half": grasp_half(fraction),
                    "stable_samples": count,
                }

    def matches(self, half):
        if half not in ("upper", "lower"):
            raise ValueError("grasp_half must be upper or lower")
        return all(self.events.get(label, {}).get("half") == half for label in self.labels)

    def snapshot(self):
        return deepcopy({"pending": self.pending, "events": self.events})

    def restore(self, state):
        self.pending, self.events = deepcopy(state["pending"]), deepcopy(state["events"])


class BottlesExpert(MotionExpert):
    def solve(self):
        for name, value in {
            "lift_frames": 10,
            "descend_frames": 6,
            "jaw_frames": 3,
            "grasp_hold": 3,
            "grasp_feedback_iterations": 0,
            "joint_reorient": True,
            "min_reorient_duration": 0.9,
            "protected_pregrasp_labels": ("bottle0",),
            "translation_step": 0.012,
            "overlap_disposal": True,
            "compact_handover": True,
        }.items():
            self.options.setdefault(name, value)
        half = getattr(self.env, "grasp_half", "upper")
        fraction = 0.60 if half == "upper" else 0.28
        for label in ("bottle3", "bottle0", "bottle2", "bottle1"):
            self.options["joint_carry"] = False
            self.options["direct_joint_carry"] = False
            self.options["grasp_flips"] = (
                (-1.0,) if label == "bottle0" and half == "lower" else (1.0, -1.0)
            )
            if label == "bottle2" and half == "lower":
                self.options["grasp_flips"] = (1.0,)
            if label == "bottle0" and half == "lower":
                self.options["translation_step"] = 0.020
            if self.options.get("overlap_disposal", False) and label in ("bottle2", "bottle1"):
                self.options.update(translation_step=0.02, pregrasp_max_delta=0.18)
            obj = self.object(label)
            lo, hi = self.bounds(label)
            local = np.array([0.0, 0.0, lo[2] + fraction * (hi[2] - lo[2])])
            point = (obj @ np.r_[local, 1.0])[:3]
            # Side approach for upright bottles, top approach for the native lying bottle.
            if abs(obj[2, 2]) > 0.7:
                approach = np.array([0.0, 1.0, 0.0])
                closing = np.array([1.0, 0.0, 0.0])
                grasp = np.eye(4)
                grasp[:3, :3] = np.column_stack((approach, closing, np.cross(approach, closing)))
                grasp[:3, 3] = point
            else:
                closing = np.cross([0, 0, 1], obj[:3, 2])
                grasp = downward_grasp(point + [0, 0, 0.006], closing)
            width = min(hi[0] - lo[0], hi[1] - lo[1])
            opening = float(np.clip((width / 2 + 0.006) / 0.054, 0.2, 0.85))
            self.pickup(
                label,
                grasp,
                min(opening, 0.2),
                lift=0.14,
            )
            if label == "bottle0" and half == "lower":
                self.options["translation_step"] = 0.012
            if label == "bottle0" and self.options.get("compact_handover", False):
                self.options.update(
                    tcp_settle_frames=1,
                    jaw_hold_frames=1,
                    planner_hold_frames=1,
                    home_max_delta=0.18,
                    home_hold_frames=4,
                )
            if self.arm == "right":
                self.handover_bottle(label, half)
            goal = self.object(label)
            goal[:3, 3] = [-0.55, -0.25, 0.95]
            if label != "bottle3":
                horizontal = np.column_stack(([0.0, 1, 0], [-1.0, 0, 0], [0.0, 0, 1]))
                goal[:3, :3] = horizontal @ self.held_transform[:3, :3]
                self.options["direct_joint_carry"] = True
            self.carry(goal, radius=0.14)
            self.phase = label + "_drop_into_bin"
            if self.options.get("overlap_disposal", False) and (
                label != "bottle3" or half == "lower"
            ):
                self.phase = label + "_release"
                self.jaws(1.0, frames=2)
                self.hold(2)
                self.held_label = None
                self.phase = label + "_retreat"
                retreat = self.tcp()
                retreat[2, 3] += 0.03
                self.move_tcp(retreat, frames=4)
            else:
                self.release(retreat=0.03)
            # Clear the previous disposal pose before crossing the scene again;
            # direct joint interpolation from the bin sweeps through bottle0.
            if label == "bottle3":
                self.phase = "clear_bin_return"
                if half == "lower" and self.options.get("overlap_disposal", False):
                    # The right pickup can start while the empty left arm
                    # returns from the bin; neither object nor clock is reset.
                    self.pending_arm_home = {
                        "offset": self.offset,
                        "start": self.action[self.offset : self.offset + 7].copy(),
                        "step": 0,
                        "frames": 12,
                    }
                else:
                    self.move_joints(self.home, max_delta=0.18)
                    self.hold(2)
        return self.finish()

    def handover_bottle(self, label, half):
        goal = self.object(label)
        goal[:3, 3] = [0.0, -0.26, 1.0]
        if label == "bottle2" and half == "lower":
            # Reorient the held lying bottle upright so the two gripping regions
            # are vertically separated. The source pose and first grip are intact.
            giver_orientation = np.column_stack(([0.0, 1, 0], [-1.0, 0, 0], [0.0, 0, 1]))
            goal[:3, :3] = giver_orientation @ self.held_transform[:3, :3]
            if goal[2, 2] < 0:
                giver_orientation[:, 1:3] *= -1
                goal[:3, :3] = giver_orientation @ self.held_transform[:3, :3]
            goal[:3, 3] = [0.10, -0.24, 1.0]
            raised = goal.copy()
            raised[2, 3] = 1.0
            self.phase = label + "_upright_for_handover"
            self.options["smooth_tcp"] = True
            self.move_tcp(raised @ np.linalg.inv(self.held_transform), frames=32)
            self.options["smooth_tcp"] = False
            if np.linalg.norm(self.object(label)[:3, 3] - raised[:3, 3]) > 0.025:
                raise ExpertFailure("Lying bottle displaced while turning upright")
            self.held_transform = np.linalg.inv(self.tcp()) @ self.object(label)
        else:
            self.carry(goal, radius=0.14)
        self.options["direct_joint_carry"] = False
        donor = self.arm
        self.select_arm("left")
        obj = self.object(label)
        lo, hi = self.bounds(label)
        # Receiving grip may use the other half; only first pickup is prescribed.
        fraction = 0.28 if half == "upper" else 0.68
        if label == "bottle2" and half == "lower":
            fraction = 0.75
        local = [0.0, 0.0, lo[2] + fraction * (hi[2] - lo[2]), 1.0]
        point = (obj @ local)[:3]
        grasp = np.eye(4)
        grasp[:3, :3] = np.column_stack(([1.0, 0, 0], [0.0, 1, 0], [0.0, 0, 1]))
        grasp[:3, 3] = point
        self.phase = label + "_receiver_approach"
        compact = self.options.get("compact_handover", False)
        self.approach_receive(grasp, frames=6 if compact else 10)
        self.jaws(0.2 if half == "upper" else 0.0)
        self.select_arm(donor)
        self.jaws(1.0)
        retreat = self.tcp()
        upright_lower = label == "bottle2" and half == "lower"
        clearance = 0.055 if upright_lower else (0.012 if label == "bottle2" else 0.025)
        retreat[:3, 3] -= retreat[:3, 0] * clearance
        # The upright lower grip leaves the donor fingers around the body.
        # Withdraw fully before its return-to-home arc can sweep the bottle.
        self.move_tcp(retreat, frames=6 if upright_lower else (3 if compact else 4))
        if label != "bottle2" or upright_lower:
            retreat[0, 3] += 0.15 if upright_lower else 0.10
            if upright_lower:
                retreat[1, 3] += 0.045
            self.move_tcp(retreat, frames=6 if upright_lower else (4 if compact else 6))
        cleared = self.action.copy()
        cleared[self.offset : self.offset + 7] = self.home[self.offset : self.offset + 7]
        if self.options.get("overlap_disposal", False):
            current = self.action[self.offset : self.offset + 7].copy()
            self.pending_arm_home = {
                "offset": self.offset,
                "start": current,
                "step": 0,
                "frames": max(
                    10,
                    int(
                        np.ceil(
                            np.max(np.abs(current - self.home[self.offset : self.offset + 7]))
                            / 0.14
                        )
                    ),
                ),
            }
        else:
            self.move_joints(cleared, max_delta=0.14)
        self.select_arm("left")
        if self.options.get("overlap_disposal", False):
            # Let the released donor clear while the receiver stays still, then
            # measure retention against a settled grasp rather than during slip.
            self.hold(6)
        before = self.object(label)
        probe = self.tcp()
        probe[2, 3] += 0.02
        self.move_tcp(probe, frames=4 if compact else 5)
        self.hold(2 if compact else 4)
        retained_lift = float(self.object(label)[2, 3] - before[2, 3])
        self.metrics.setdefault("handover_probes", []).append(
            {"label": label, "lift_m": retained_lift}
        )
        if retained_lift < 0.01:
            raise ExpertFailure(f"Failed physical handover of {label}")
        self.held_transform = np.linalg.inv(self.tcp()) @ self.object(label)
        self.metrics.setdefault("handovers", []).append(label)


def solve(adapter, entry):
    """Physical robot pickup, transport/handover and disposal; no state fixture."""

    result = BottlesExpert(adapter, entry).solve()
    if not adapter.check_success(entry)["success"]:
        raise RuntimeError(f"Physical bottle solver failed: {result}")
    return result


def __getattr__(name):
    """Load the native subclass on demand, after Isaac AppLauncher starts.

    RoboDojo's task registry obtains it with getattr(module, task_name).
    Geometry, diagnostics and the physical expert remain importable on CPU.
    """
    if name != "put_bottles_into_dustbin_motion":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from task.RoboDojo.tasks.put_bottles_into_dustbin import put_bottles_into_dustbin
    from transforms3d.quaternions import quat2mat

    class put_bottles_into_dustbin_motion(MotionSceneMixin, put_bottles_into_dustbin):
        """Mother: put_bottles_into_dustbin; change: pedestal and first-grasp half.
        Success: all native disposal checks plus first-pickup evidence for every bottle.
        """

        mother_task = "put_bottles_into_dustbin"
        xsteer_task_name = "put_bottles_into_dustbin_motion"
        raised_labels = ("bottle0", "bottle1", "bottle2", "bottle3")

        def __init__(self, config, app, *, pedestal_height=0.04, grasp_half="upper", **kwargs):
            if grasp_half not in ("upper", "lower"):
                raise ValueError("grasp_half must be upper or lower")
            self.grasp_half = grasp_half
            self.pedestal_height = positive_metres(pedestal_height, "pedestal_height")
            self._grasp_sampling = False
            self.motion_prompt = (
                f"Pick up the bottles by grasping the {grasp_half} half of each bottle’s body "
                "and throw them into the dustbin, using handover when needed."
            )
            if "obstacle_enabled" in kwargs:
                raise ValueError(
                    "Motion tasks always include their scene modification; "
                    "obstacle_enabled is unsupported"
                )
            super().__init__(config, app, **kwargs)

        def reset(self, seed=None, options=None):
            self._grasp_sampling = False
            super().reset(seed=seed, options=options)

        def run_reward(self):
            from utils.transformer import safe_deepcopy_keep_callable

            lm, rm = self.scene_manager.layout_manager, self.reward_manager
            self.grasp_history = GraspHistory(self.raised_labels, int(np.ceil(0.12 / self.dt)))
            self._grasp_initial_z, self._grasp_bounds = {}, {}
            for label in self.raised_labels:
                p, _ = lm.get_instance_pose(env_idx=0, label=label, relative=False)
                self._grasp_initial_z[label] = float(p[2])
                meta = lm.get_instance_metadata(0, label=label)
                v = np.asarray(meta["geometry"]["aligned_bbox"]["vertices"])
                self._grasp_bounds[label] = (v.min(0), v.max(0))
            rm.func_parser.motion_bottle_grasp_half = lambda args: float(
                self.grasp_history.matches(self.grasp_half)
            )
            rm.check(
                [
                    *self._combined_item_score_options(4)[0],
                    rm.all_robot_back_to_origin(),
                    ("motion_bottle_grasp_half", {}),
                ]
            )
            self._motion_native_checks = safe_deepcopy_keep_callable(rm.check_list[0])
            self._grasp_sampling = True

        def sim_step(self, render=True):
            super().sim_step(render=render)
            if not self._grasp_sampling:
                return
            lm, rm = self.scene_manager.layout_manager, self.robot_manager
            grippers = []
            for robot in rm.robot_list:
                if robot.robot_type != "arm":
                    continue
                pose = np.asarray(rm.get_real_endpose(robot, is_relative=False)[0])
                tcp = pose[:3] + quat2mat(pose[3:]) @ [0.145, 0, 0]
                # Use the native actuator mapping, including mirrored finger signs.
                measured = float(rm.get_end_effector_real_val(robot)[0][0])
                lower, upper = robot.gripper_scale
                opening = (measured - lower) / (upper - lower)
                if robot.gripper_move["sign"] != 1:
                    opening = 1 - opening
                grippers.append((robot.arm_name, tcp, opening))
            samples = {}
            for label in self.raised_labels:
                p, q = lm.get_instance_pose(env_idx=0, label=label, relative=False)
                from platforms.robodojo.adapter import as_numpy

                p, q = as_numpy(p), as_numpy(q)
                if p[2] < self._grasp_initial_z[label] + 0.025:
                    continue
                lo, hi = self._grasp_bounds[label]
                for arm, tcp, opening in grippers:
                    local = (tcp - p) @ quat2mat(q)
                    fraction = (local[2] - lo[2]) / (hi[2] - lo[2])
                    radius = max(hi[0] - lo[0], hi[1] - lo[1]) / 2
                    if opening < 0.9 and np.linalg.norm(local[:2]) < radius + 0.008:
                        if 0 <= fraction <= 1:
                            samples[label] = (arm, local.tolist(), float(fraction))
                            break
            self.grasp_history.update(samples)

        def get_task_state(self):
            return {"version": 1, "history": self.grasp_history.snapshot()}

        def set_task_state(self, state):
            if state["version"] != 1:
                raise ValueError("Unsupported grasp-history snapshot")
            self.grasp_history.restore(state["history"])

        def get_task_success(self):
            result = super().get_task_success()
            result["rubric"]["first_grasps"] = self.grasp_history.snapshot()["events"]
            result["rubric"]["grasp_half_valid"] = self.grasp_history.matches(self.grasp_half)
            return result

        def gen_detailed_instruction(self, env_idx):
            return super().gen_detailed_instruction(env_idx) + (
                f"\n\nAt the first stable pickup, grasp the {self.grasp_half} "
                "half of each bottle body."
            )

    globals()[name] = put_bottles_into_dustbin_motion
    return put_bottles_into_dustbin_motion
