"""Motion candidates with physical barriers and stepwise constraint evidence."""

import numpy as np
import sapien
from envs.move_playingcard_away import move_playingcard_away
from envs.place_fan import place_fan
from envs.utils import ArmTag, create_actor, create_box

from .geometry import bounds
from .motion_evidence import MotionEvidence, entity_ids
from .paired import PairedMixin


class MotionMixin(PairedMixin):
    conditions = ()

    def setup_demo(self, **kwargs):
        self.variant = kwargs.pop("variant")
        self.constraint_enabled = kwargs.pop("constraint_enabled", True)
        self.condition = self.variant
        self.scene_seed = kwargs.get("seed", 0)
        self.layout_rng = np.random.default_rng(self.scene_seed)
        # Deliberately bypass PairedMixin: mirrors have different geometry.
        super(PairedMixin, self).setup_demo(**kwargs)
        if hasattr(self, "prepare_initial"):
            self.prepare_initial()
        self.initial_poses = {name: obj.get_pose() for name, obj in self.objects.items()}
        self.evidence = MotionEvidence(self)
        step = self.scene.step

        def record():
            step()
            self.evidence.sample()

        self.scene.step = record

    def barrier(self, low, high):
        low, high = np.asarray(low), np.asarray(high)
        if not self.constraint_enabled:
            return
        obstacle = create_box(
            self,
            sapien.Pose((low + high) / 2),
            (high - low) / 2,
            color=[0.75, 0.38, 0.08],
            name=f"motion_obstacle_{len(self.obstacles)}",
            is_static=True,
        )
        self.obstacles.append(obstacle)

    def finish_scene(self):
        self.objects = {"subject": self.subject, "destination": self.destination}
        self.objects.update({f"obstacle_{i}": obj for i, obj in enumerate(self.obstacles)})
        for obj in self.objects.values():
            self.add_prohibit_area(obj, padding=0.02)

    def configure_oracle(self):
        import mplib
        from mplib.collision_detection import fcl

        for arm in ("left", "right"):
            oracle = getattr(self.robot, arm + "_planner")
            oracle.motion_fallback = True
            world = oracle.planner.planning_world
            for i, obstacle in enumerate(self.obstacles):
                body = obstacle.actor.find_component_by_type(sapien.physx.PhysxRigidStaticComponent)
                shape = body.collision_shapes[0]
                pose = obstacle.get_pose() * shape.local_pose
                world.add_object(
                    f"motion_obstacle_{i}",
                    fcl.CollisionObject(fcl.Box(2 * shape.half_size), mplib.Pose(pose.p, pose.q)),
                )

    def plan_direct_carry(self):
        """Remove planning obstacles only; the negative rollout still uses physical barriers."""
        for arm in ("left", "right"):
            world = getattr(self.robot, arm + "_planner").planner.planning_world
            for i in range(len(self.obstacles)):
                world.remove_object(f"motion_obstacle_{i}")

    def motion_support_ids(self):
        return {self.table.per_scene_id} | entity_ids(self.destination)

    def checked_grasp(self, actor, arm, pre_dis=0.08, grasp_dis=0.0, contact_ids=None):
        """Check both approach endpoints; upstream only selects a reachable pre-pose."""
        import mplib
        import transforms3d as t3d
        from envs.utils import Action

        planner = getattr(self.robot, str(arm) + "_planner").planner
        qpos = getattr(self.robot, str(arm) + "_entity").get_qpos()

        def reachable(pre, grasp):
            if pre is None or grasp is None:
                return False
            q = qpos.copy()
            for pose in (pre, grasp):
                result = planner.plan_pose(
                    mplib.Pose(pose[:3], pose[3:]), q, time_step=1 / 250, planning_time=2
                )
                if result["status"] != "Success":
                    return False
                q[planner.move_group_joint_indices] = result["position"][-1]
            return True

        def actions(pre, grasp):
            return arm, [
                Action(arm, "move", target_pose=list(pre)),
                Action(arm, "move", target_pose=list(grasp), constraint_pose=[1, 1, 1, 0, 0, 0]),
                Action(arm, "close", target_gripper_pos=0.0),
            ]

        pre, grasp = self.choose_grasp_pose(
            actor, arm, pre_dis=pre_dis, target_dis=grasp_dis, contact_point_id=contact_ids
        )
        if reachable(pre, grasp):
            return actions(pre, grasp)
        ids = (
            contact_ids if contact_ids is not None else [i for i, _ in actor.iter_contact_points()]
        )
        for point_id in ids:
            contact = actor.get_contact_point(point_id, "matrix")
            rotation = contact[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
            origin = np.r_[
                contact[:3, 3] - (0.12 + pre_dis) * rotation[:, 0],
                t3d.quaternions.mat2quat(rotation),
            ]
            for pre in self.robot.create_target_pose_list(
                origin, actor.get_contact_point(point_id), arm
            ):
                grasp = np.asarray(pre).copy()
                grasp[:3] += (pre_dis - grasp_dis) * t3d.quaternions.quat2mat(grasp[3:])[:, 0]
                if reachable(pre, grasp):
                    return actions(pre, grasp)
        raise RuntimeError("No collision-free pre-grasp and grasp pose for the selected contacts")

    def success_rubric(self, condition=None):
        e = self.evidence
        return dict(
            native_goal=self.native_success(),
            target_region=self.target_region(),
            released=self.both_grippers_open(),
            supported=e.supported,
            stable=e.settled(),
            physically_grasped=e.grasped,
            passage=e.route_passed if self.constraint_enabled else True,
            obstacle_clear=not e.obstacle_hits,
        )

    def move_subject(self, arm, point):
        pose = np.asarray(self.get_arm_pose(arm))
        pose[:3] += np.asarray(point) - self.subject.get_pose().p
        self.move(self.move_to_pose(arm, pose))


class MotionFan(MotionMixin, place_fan):
    """Mother task: place_fan.
    Change: a tall divider leaves only the indicated lateral passage.
    Success: native facing/placement goal, stable release and collision-free passage.
    """

    def load_actors(self):
        side = -1 if self.variant == "left" else 1
        jitter = self.layout_rng.uniform(-0.008, 0.008)
        self.fan_id = 4
        self.fan = self.subject = create_actor(
            self,
            sapien.Pose([side * 0.045, -0.26 + jitter, 0.74], [0.707, 0.707, 0, 0]),
            "099_fan",
            model_id=4,
            convex=True,
        )
        self.fan.set_mass(0.01)
        self.pad = self.destination = create_box(
            self,
            sapien.Pose([side * 0.18, -0.04 + jitter, 0.74]),
            [0.05, 0.05, 0.001],
            color=[0.05, 0.2, 0.85],
            name="fan_mat",
            is_static=True,
        )
        self.target_pose = self.pad.get_pose().p.tolist() + [1, 0, 0, 0]
        self.obstacles = []
        extent = [-0.12, 1.2] if side < 0 else [-1.2, 0.12]
        self.barrier([extent[0], -0.145, 0.735], [extent[1], -0.115, 1.8])
        for obstacle in self.obstacles:
            obstacle.actor.find_component_by_type(
                sapien.render.RenderBodyComponent
            ).visibility = 0.22
        self.crossing_plane = (1, -0.13)
        self.passage = (0, -0.12 if side < 0 else 0.12, side)
        self.finish_scene()

    def native_success(self):
        return bool(place_fan.check_success(self))

    def target_region(self):
        return True  # Native fan position tolerance is retained.

    def play_once(self, direct=False):
        side = -1 if self.variant == "left" else 1
        arm = ArmTag("left" if side < 0 else "right")
        self.move(self.grasp_actor(self.fan, arm_tag=arm, pre_grasp_dis=0.07, contact_point_id=1))
        self.move(self.move_by_displacement(arm, z=0.08))
        if direct:
            self.plan_direct_carry()
        if not direct:
            p = self.subject.get_pose().p.copy()
            p[0] = side * 0.29
            self.move_subject(arm, p)
            p[1] = -0.04
            self.move_subject(arm, p)
        self.move(
            self.place_actor(
                self.fan,
                arm_tag=arm,
                target_pose=self.target_pose,
                constrain="align",
                pre_dis=0.04,
                dis=0.005,
            )
        )
        self.move(self.move_by_displacement(arm, z=0.08))
        return self.info


class MotionCards(MotionMixin, move_playingcard_away):
    """Mother task: move_playingcard_away.
    Change: a tall obstacle closes either the near or far transport passage.
    Success: same-side outward placement with table support and no obstacle contact.
    """

    def load_actors(self):
        jitter = self.layout_rng.uniform(-0.008, 0.008)
        row_y = -0.04 if self.variant == "near" else -0.23
        self.destination_x = -0.34 if self.variant == "near" else -0.28
        self.playingcards_id = 0
        self.playingcards = self.subject = create_actor(
            self,
            sapien.Pose([-0.065, row_y + jitter, 0.74], [0.5, 0.5, 0.5, 0.5]),
            "081_playingcards",
            model_id=0,
            convex=True,
        )
        self.destination = create_box(
            self,
            sapien.Pose(
                [self.destination_x, (row_y if self.variant == "near" else 0.025) + jitter, 0.74]
            ),
            [0.045, 0.06, 0.001],
            color=[0.05, 0.2, 0.85],
            name="cards_target",
            is_static=True,
        )
        self.target_pose = self.playingcards.get_pose()
        self.obstacles = []
        extent = [-0.12, 0.8] if self.variant == "near" else [-1.0, -0.10]
        self.barrier([-0.21, extent[0], 0.735], [-0.18, extent[1], 1.8])
        for obstacle in self.obstacles:
            obstacle.actor.find_component_by_type(
                sapien.render.RenderBodyComponent
            ).visibility = 0.22
        self.crossing_plane = (0, -0.195)
        self.passage = (
            1,
            -0.12 if self.variant == "near" else -0.10,
            -1 if self.variant == "near" else 1,
        )
        self.finish_scene()

    def native_success(self):
        return bool(move_playingcard_away.check_success(self))

    def target_region(self):
        return bool(
            np.all(
                np.abs(self.subject.get_pose().p[:2] - self.destination.get_pose().p[:2]) < 0.055
            )
        )

    def play_once(self, direct=False):
        arm = ArmTag("left" if self.variant == "near" else "right")
        self.move(self.grasp_actor(self.subject, arm_tag=arm, pre_grasp_dis=0.1, grasp_dis=0.01))
        self.move(self.move_by_displacement(arm, z=0.035))
        if self.variant == "far":
            import transforms3d as t3d

            pose = np.asarray(self.get_arm_pose(arm))
            rotation = t3d.axangles.axangle2mat([0, 1, 0], np.pi / 3)
            center = self.subject.get_pose().p
            pose[:3] = center + rotation @ (pose[:3] - center)
            pose[3:] = t3d.quaternions.mat2quat(rotation @ t3d.quaternions.quat2mat(pose[3:]))
            self.move(self.move_to_pose(arm, pose))
        if direct:
            self.plan_direct_carry()
        if not direct:
            p = self.subject.get_pose().p.copy()
            p[1] = -0.25 if self.variant == "near" else 0.025
            self.move_subject(arm, p)
            p[0] = self.destination_x
            self.move_subject(arm, p)
        p = self.subject.get_pose().p.copy()
        p[:2] = self.destination.get_pose().p[:2]
        self.move_subject(arm, p)
        self.move(
            self.move_by_displacement(
                arm, z=float(bounds(self.destination)[1][2] + 0.004 - bounds(self.subject)[0][2])
            )
        )
        self.move(self.open_gripper(arm))
        if self.variant == "far":
            self.move(self.move_by_displacement(arm, x=0.06, z=0.025))
        else:
            self.move(self.move_by_displacement(arm, z=0.08))
        return self.info


TASK_CLASSES = {"Motion_place_fan": MotionFan, "Motion_move_playingcard_away": MotionCards}
