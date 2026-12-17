"""Physical RoboTwin execution candidates. Only normal observations reach the agent."""

import numpy as np
import sapien
from envs.handover_block import handover_block
from envs.utils.actor_utils import Actor

from . import uses_revised_e_eval
from .common import RecoveryTask


def box(env, name, position, parts, color, mass, friction):
    builder = env.scene.create_actor_builder()
    material = sapien.physx.PhysxMaterial(friction, friction, 0)
    visual = sapien.render.RenderMaterial(base_color=[*color, 1])
    for local, half in parts:
        pose = sapien.Pose(local)
        builder.add_box_collision(pose=pose, half_size=half, material=material)
        builder.add_box_visual(pose=pose, half_size=half, material=visual)
    builder.set_initial_pose(sapien.Pose(position))
    return Actor(builder.build(name=name), {}, mass=mass)


def outline(env, xy, half, z):
    builder = env.scene.create_actor_builder()
    material = sapien.render.RenderMaterial(base_color=[0.13, 0.8, 0.28, 1])
    for axis in (0, 1):
        for sign in (-1, 1):
            center = np.array([*xy, z])
            center[axis] += sign * half[axis]
            size = [*half, 0.0003]
            size[axis] = 0.001
            builder.add_box_visual(pose=sapien.Pose(center), half_size=size, material=material)
    return builder.build_static(name="target_outline")


class EccentricPush(RecoveryTask):
    """A solid box with an internal lateral ballast and a marked target footprint."""

    report_final_success = True

    def setup_demo(self, seed, **kwargs):
        rng = np.random.default_rng([seed, 102])
        self.ballast = rng.choice([-1, 1]) * rng.uniform(0.022, 0.029)
        self.pushed = False
        self.lifted = False
        self._init_task_env_(seed=seed, **kwargs)

    def load_actors(self):
        self.table_height = 0.74 + self.table_z_bias
        xy = np.array([-0.22, -0.09]) + np.random.uniform(-0.007, 0.007, 2)
        self.start_xy = xy.copy()
        self.goal = xy + [0.16, 0.0]
        self.crate = box(
            self,
            "crate",
            [*xy, self.table_height + 0.021],
            [
                ([0, 0, 0.004], [0.034, 0.05, 0.016]),
                ([0, -0.038, -0.014], [0.029, 0.007, 0.006]),
                ([0, 0.038, -0.014], [0.029, 0.007, 0.006]),
            ],
            [0.82, 0.49, 0.22],
            0.18,
            0.30,
        )
        body = self.crate.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        body.cmass_local_pose = sapien.Pose([0, self.ballast, 0])
        body.inertia = [0.00015, 0.00010, 0.00022]
        outline(self, self.goal, [0.045, 0.061], self.table_height + 0.001)
        self.dynamic_objects = self.scene_objects = {"crate": self.crate}

    def after_step(self):
        self.pushed |= bool(
            self.robot_touching("crate") and self.crate.get_pose().p[0] > self.start_xy[0] + 0.005
        )
        # Rocking on a skid raises the center without lifting the crate off the table.
        if self.crate.get_pose().p[2] > self.table_height + 0.037:
            self.lifted |= not self.check_actors_contact("crate", "table")
        super().after_step()

    def _rubric(self):
        pose = self.crate.get_pose()
        rotation = pose.to_transformation_matrix()[:3, :3]
        footprint = np.abs(rotation[:2, :]) @ [0.034, 0.05, 0.020]
        tolerance = 0.004 if uses_revised_e_eval(self) else 0.0
        return {
            "pushed_on_table": bool(
                self.pushed and not self.lifted and self.check_actors_contact("crate", "table")
            ),
            "inside_outline": bool(
                np.all(
                    np.abs(pose.p[:2] - self.goal) + footprint
                    <= np.array([0.045, 0.061]) + tolerance
                )
            ),
            "straight": bool(abs(rotation[0, 0]) > np.cos(np.deg2rad(8)) and rotation[2, 2] > 0.99),
            "released": not self.robot_touching("crate"),
            "stationary": self.stationary("crate"),
        }


class PullBoard(RecoveryTask):
    """Slide out the handled plate from under an upright freestanding load."""

    board_parts = [
        ([0, 0, 0], [0.085, 0.045, 0.003]),
        ([-0.098, 0, 0], [0.021, 0.016, 0.003]),
        ([-0.111, 0, 0.018], [0.009, 0.018, 0.016]),
    ]
    load_half = (0.016, 0.016, 0.034)

    report_final_success = True

    def setup_demo(self, seed, **kwargs):
        rng = np.random.default_rng([seed, 103])
        self.interface_friction = float(rng.uniform(0.10, 0.30))
        self.clear_ticks = 0
        self.contacted_board = self.touched_load = self.completed_pull = self.recontacted = False
        self._init_task_env_(seed=seed, **kwargs)

    def load_actors(self):
        table = 0.74 + self.table_z_bias
        xy = np.array([-0.14, -0.05]) + np.random.uniform(-0.008, 0.008, 2)
        self.start = xy.copy()
        self.board = box(
            self,
            "board",
            [*xy, table + 0.004],
            self.board_parts,
            [0.64, 0.41, 0.22],
            0.09,
            self.interface_friction,
        )
        self.load = box(
            self,
            "load",
            [*xy, table + 0.042],
            [([0, 0, 0], self.load_half)],
            [0.88, 0.77, 0.25],
            0.07,
            self.interface_friction,
        )
        self.zone_half = 0.055
        outline(self, xy, [self.zone_half, self.zone_half], table + 0.001)
        self.dynamic_objects = self.scene_objects = {"board": self.board, "load": self.load}

    def after_step(self):
        contact = self.robot_touching("board")
        self.contacted_board |= contact
        if self.robot_touching("load") and not self.touched_load:
            self.load_contact_xy = self.load.get_pose().p[:2].copy()
            self.touched_load = True
        if self.completed_pull and contact:
            self.recontacted = True
        self.clear_ticks = 0 if contact else self.clear_ticks + 1
        if (
            self.contacted_board
            and self.clear_ticks >= 30
            and np.linalg.norm(self.board.get_pose().p[:2] - self.start) > 0.025
        ):
            self.completed_pull = True
        super().after_step()

    def board_clear(self):
        if self.check_actors_contact("board", "load"):
            return False
        board = self.board.get_pose().to_transformation_matrix()
        load = self.load.get_pose().to_transformation_matrix()
        # The ground projection of a rotated box is a zonotope. Separating axes
        # are the normals to the projected edge directions of the two boxes.
        edges = np.concatenate((board[:2, :3], load[:2, :3]), axis=1)
        axes = np.column_stack((-edges[1], edges[0]))
        load_extent = np.abs(axes @ load[:2, :3]) @ self.load_half
        for local, half in self.board_parts:
            delta = board[:2, 3] + board[:2, :3] @ local - load[:2, 3]
            extent = np.abs(axes @ board[:2, :3]) @ half + load_extent
            if not np.any(np.abs(axes @ delta) > extent):
                return False
        return True

    def _rubric(self):
        pose = self.load.get_pose()
        return {
            "board_clear": self.board_clear(),
            "load_on_table": self.check_actors_contact("load", "table"),
            "inside_outline": bool(
                np.all(
                    np.abs(pose.p[:2] - self.start)
                    + np.abs(pose.to_transformation_matrix()[:2, :3]) @ self.load_half
                    <= self.zone_half
                )
            ),
            "upright": bool(pose.to_transformation_matrix()[2, 2] > 0.985),
            "load_stationary": self.stationary("load"),
            "single_pull": bool(
                self.contacted_board and not self.recontacted and not self.touched_load
            ),
        }


class DynamicHandover(handover_block):
    """Native transfer with seed-specific contact friction; verify both hands carried the block."""

    report_final_success = True

    touching = staticmethod(RecoveryTask.touching)

    def setup_demo(self, seed, **kwargs):
        self.giver_held = self.receiver_held = self.in_transfer = False
        self.grip_friction = float(np.random.default_rng([seed, 110]).uniform(0.20, 0.65))
        super().setup_demo(seed=seed, **kwargs)

    def load_actors(self):
        super().load_actors()
        body = self.box.actor.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        if uses_revised_e_eval(self):
            # The native actor sets the mass after building its single uniform box.
            # Set the principal moments for that mass in the existing local axes.
            (shape,) = body.collision_shapes
            geometry_mass = 8 * np.prod(shape.half_size.astype(float)) * shape.density
            body.inertia = body.inertia * (body.mass / geometry_mass)
        material = sapien.physx.PhysxMaterial(self.grip_friction, self.grip_friction, 0)
        for shape in body.collision_shapes:
            shape.physical_material = material

    def after_step(self):
        contacts = set()
        for c in self.scene.get_contacts():
            names = {b.entity.name for b in c.bodies}
            if self.box.actor.name in names and RecoveryTask.touching(c):
                contacts.update(names)
        airborne = "table" not in contacts and self.target_box.actor.name not in contacts
        giver = {"fl_link7", "fl_link8"} <= contacts
        receiver = {"fr_link7", "fr_link8"} <= contacts
        self.giver_held |= airborne and giver
        if not airborne or not (giver or receiver):
            self.in_transfer = False
        elif giver:
            self.in_transfer = True
        if self.in_transfer and receiver and not contacts.intersection({"fl_link7", "fl_link8"}):
            self.receiver_held = True

    def end_on_pad(self):
        # The unmarked cuboid's two ends have the same dimensions and material.
        end = min((self.box.get_functional_point(i, "pose").p for i in (0, 1)), key=lambda p: p[2])
        pad = self.target_box.get_functional_point(1, "pose").p
        return bool(np.all(np.abs(end[:2] - pad[:2]) < 0.03) and abs(end[2] - pad[2]) < 0.01)

    def rubric(self):
        return {
            "giver_held": bool(self.giver_held),
            "receiver_held": bool(self.receiver_held),
            "placed": bool(
                self.end_on_pad()
                and any(
                    {b.entity.name for b in c.bodies}
                    == {self.box.actor.name, self.target_box.actor.name}
                    and RecoveryTask.touching(c)
                    for c in self.scene.get_contacts()
                )
                and not RecoveryTask.robot_touching(self, self.box.actor.name)
            ),
        }

    def check_success(self):
        return all(self.rubric().values())
