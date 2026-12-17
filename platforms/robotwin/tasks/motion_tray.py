"""Loaded-tray Motion candidate with a physically initialized occupied gripper."""

import numpy as np
import sapien
from envs.press_stapler import press_stapler
from envs.utils import ArmTag, create_actor, create_box

from .motion import MotionMixin


class MotionStapler(MotionMixin, press_stapler):
    """Mother task: press_stapler.
    Change: the other gripper must continuously support a loaded tray.
    Success: native top contact by the free arm while tray and load remain supported.
    """

    def load_actors(self):
        side = 1 if self.variant == "left" else -1
        self.stapler_id = 0
        self.stapler = self.subject = create_actor(
            self,
            sapien.Pose([-side * 0.15, -0.03, 0.74], [0.5, 0.5, 0.5, 0.5]),
            "048_stapler",
            model_id=0,
            convex=True,
            is_static=True,
        )
        self.destination = self.stapler
        self.tray = create_box(
            self,
            sapien.Pose([side * 0.24, -0.16, 0.75]),
            [0.11, 0.07, 0.008],
            color=[0.18, 0.3, 0.42],
            name="loaded_tray",
        )
        from envs.utils.actor_utils import Actor

        config = self.tray.config
        pose = self.tray.get_pose()
        self.scene.remove_entity(self.tray.actor)
        builder = self.scene.create_actor_builder()
        material = sapien.render.RenderMaterial(base_color=[0.18, 0.3, 0.42, 1])
        for center, size in [
            ([0, 0, 0], [0.11, 0.07, 0.008]),
            ([0, 0, 0.033], [0.015, 0.018, 0.025]),
        ]:
            builder.add_box_collision(pose=sapien.Pose(center), half_size=size)
            builder.add_box_visual(pose=sapien.Pose(center), half_size=size, material=material)
        builder.initial_pose = pose
        self.tray = Actor(builder.build(name="loaded_tray"), config)
        self.tray.set_mass(0.08)
        for point in self.tray.config["contact_points_pose"]:
            point[2][3] = 0.04 / self.tray.config["scale"][2]
        self.load = create_box(
            self,
            sapien.Pose([side * 0.31, -0.16, 0.782]),
            [0.018, 0.018, 0.022],
            color=[0.9, 0.45, 0.1],
            name="tray_load",
        )
        self.load.set_mass(0.02)
        self.obstacles = []
        self.finish_scene()
        self.objects.update(tray=self.tray, load=self.load)

    def prepare_initial(self):
        import mplib
        from envs.robot.planner import build_oracle_planners

        mplib.set_global_seed(self.scene_seed)
        build_oracle_planners(self.robot, self.scene)
        self.need_plan = True
        occupied = ArmTag(self.variant).opposite
        self.move(
            self.grasp_actor(
                self.tray, arm_tag=occupied, pre_grasp_dis=0.07, contact_point_id=[0, 1, 2, 3]
            )
        )
        self.move(self.move_by_displacement(occupied, z=0.09))
        for _ in range(250):
            self.scene.step()
        if not self.plan_success:
            raise RuntimeError("Could not physically initialize the loaded tray grasp")
        self.need_plan = False
        self.initial_tray = self.tray.get_pose()

    def native_success(self):
        return bool(press_stapler.check_success(self))

    def target_region(self):
        return True

    def held_reset_supports(self):
        tray_id = self.tray.actor.per_scene_id
        contacts = set()
        for contact in self.scene.get_contacts():
            ids = {body.entity.per_scene_id for body in contact.bodies}
            if tray_id in ids and any(np.linalg.norm(p.impulse) > 1e-7 for p in contact.points):
                contacts.update(ids - {tray_id})
        occupied = str(ArmTag(self.variant).opposite)
        held = all(group & contacts for group in self.evidence.fingers[occupied])
        upright = self.tray.get_pose().to_transformation_matrix()[2, 2] > np.cos(np.deg2rad(10))
        return {"tray"} if held and upright and self.tray.get_pose().p[2] > 0.80 else set()

    def sample_tool(self):
        e = self.evidence
        if not hasattr(e, "tray_valid"):
            e.tray_valid = True
            e.press_contact = False
            e.tray_contact_gap = 0
        tray_id, load_id = self.tray.actor.per_scene_id, self.load.actor.per_scene_id
        staple_id = self.stapler.actor.per_scene_id
        occupied = str(ArmTag(self.variant).opposite)
        contacted = set()
        supported = False
        point = np.asarray(self.stapler.get_contact_point(2))[:3]
        for c in self.scene.get_contacts():
            ids = {b.entity.per_scene_id for b in c.bodies}
            active = [p for p in c.points if np.linalg.norm(p.impulse) > 1e-7]
            if not active:
                continue
            if tray_id in ids:
                contacted.update(ids - {tray_id})
            if ids == {tray_id, load_id}:
                supported = True
            if staple_id in ids:
                if ids & {tray_id, load_id}:
                    e.tray_valid = False
                if any(ids & group for group in e.fingers[self.variant]):
                    e.press_contact |= any(
                        np.all(np.abs(p.position - point) < 0.03) for p in active
                    )
        held = all(group & contacted for group in e.fingers[occupied])
        e.tray_contact_gap = 0 if held else e.tray_contact_gap + 1
        upright = self.tray.get_pose().to_transformation_matrix()[2, 2] > np.cos(np.deg2rad(10))
        above = self.tray.get_pose().p[2] > 0.80
        e.tray_valid &= supported and upright and above and e.tray_contact_gap < 5

    def success_rubric(self, condition=None):
        e = self.evidence
        return dict(
            native_top_contact=self.native_success(),
            free_arm_contact=getattr(e, "press_contact", False),
            continuously_loaded=getattr(e, "tray_valid", True),
        )

    def play_once(self, direct=False):
        arm = ArmTag(self.variant)
        if direct:
            arm = arm.opposite
        self.move(
            self.grasp_actor(
                self.stapler, arm_tag=arm, pre_grasp_dis=0.10, grasp_dis=0.10, contact_point_id=2
            )
        )
        if not direct:
            self.move(self.close_gripper(arm_tag=arm))
        self.move(
            self.grasp_actor(
                self.stapler, arm_tag=arm, pre_grasp_dis=0.02, grasp_dis=0.02, contact_point_id=2
            )
        )
        return self.info


TASK_CLASSES = {"Motion_press_stapler": MotionStapler}
