"""Planning candidates with physical restrictions and evaluator-only contact evidence."""

import numpy as np
import sapien

from .common import RecoveryTask, primitive_box
from .physical_calibration import box, outline

ORANGE = [0.93, 0.48, 0.12]
BLUE = [0.23, 0.55, 0.77]
GREEN = [0.32, 0.72, 0.38]


class PlanningCalibration(RecoveryTask):
    report_final_success = True
    success_eval_version = "robotwin-p-success-v2"

    def setup_demo(self, seed, layout_seed=None, **kwargs):
        self.rng = np.random.default_rng([seed, 410])
        self.xy = np.array([-0.08, 0.0]) + self.rng.uniform(-0.012, 0.012, 2)
        self.layout_rng = self.rng
        if layout_seed is not None:
            # Preserve the latent RNG stream used by the original Natural trajectory.
            self.layout_rng = np.random.default_rng(layout_seed)
            self.xy = np.array([-0.08, 0.0]) + self.layout_rng.uniform(-0.012, 0.012, 2)
        self.collision_boxes = {}
        self.scene_objects = {}
        self.dynamic_objects = {}
        self.replay_contacts = set()
        self._init_task_env_(seed=seed, **kwargs)

    def point(self, x, y, z):
        return np.r_[self.xy + [x, y], 0.74 + self.table_z_bias + z]

    def add_barrier(self, name, x, y, z, half):
        self.scene_objects[name] = primitive_box(self, name, self.point(x, y, z), half, BLUE, True)

    def part(self, name, xyz, parts, color, mass):
        actor = box(self, name, self.point(*xyz), parts, color, mass, 0.48)
        self.collision_boxes[name] = np.asarray(parts)
        self.dynamic_objects[name] = self.scene_objects[name] = actor
        return actor

    def after_step(self):
        for c in self.scene.get_contacts():
            names = sorted(b.entity.name for b in c.bodies)
            if self.dynamic_objects.keys() & set(names) and self.touching(c):
                self.replay_contacts.add("/".join(names))
        super().after_step()

    def fits_compartment(self, name, low, high):
        """Test every box collider in the task frame, allowing 1 mm for contact slop."""
        transform = self.dynamic_objects[name].get_pose().to_transformation_matrix()
        rotation = transform[:3, :3]
        boxes = self.collision_boxes[name]
        centers = boxes[:, 0] @ rotation.T + transform[:3, 3] - self.point(0, 0, 0)
        radii = boxes[:, 1] @ np.abs(rotation).T
        return bool(
            np.all(centers - radii >= np.asarray(low) - 0.001)
            and np.all(centers + radii <= np.asarray(high) + 0.001)
        )

    def in_outline(self, name, center, half):
        low, high = np.subtract(center, half), np.add(center, half)
        return self.fits_compartment(name, [*low, -np.inf], [*high, np.inf])

    def supported(self, name):
        return self.check_actors_contact(name, "table")

    def tunnel(self, half_width, depth, height, slot):
        """A dead-end passage with a narrow roof slot for manipulating the contents."""
        self.tunnel_half_width = half_width
        for s in (-1, 1):
            self.add_barrier(
                f"wall_{s}",
                s * (half_width + 0.004),
                depth / 2,
                height / 2,
                [0.004, depth / 2, height / 2],
            )
            self.add_barrier(
                f"roof_{s}",
                s * (half_width + slot) / 2,
                depth / 2,
                height,
                [(half_width - slot) / 2, depth / 2, 0.004],
            )
        self.add_barrier(
            "back", 0, depth + 0.004, height / 2, [half_width + 0.008, 0.004, height / 2]
        )


class CaptiveSlider(PlanningCalibration):
    def load_actors(self):
        end = self.rng.choice([-1, 1])
        for s in (-1, 1):
            self.add_barrier(f"rail_{s}", s * 0.042, 0, 0.015, [0.005, 0.050, 0.015])
            self.add_barrier(f"lip_{s}", s * 0.032, 0, 0.021, [0.009, 0.050, 0.004])
        self.add_barrier("stop", 0, end * 0.054, 0.015, [0.042, 0.004, 0.015])
        self.workpiece = self.part(
            "slider",
            [0, 0, 0.006],
            [([0, 0, 0], [0.034, 0.017, 0.006]), ([0, 0, 0.026], [0.013, 0.013, 0.023])],
            ORANGE,
            0.09,
        )
        outline(self, self.point(-0.14, -0.06, 0)[:2], [0.047, 0.043], self.point(0, 0, 0.001)[2])

    def _rubric(self):
        return dict(
            in_target=self.in_outline("slider", [-0.14, -0.06], [0.047, 0.043]),
            supported=self.supported("slider"),
            released=self.released(),
            stationary=self.stationary("slider"),
        )


class FittedLid(PlanningCalibration):
    def setup_demo(self, seed, contact_fit=False, **kwargs):
        self.contact_fit = contact_fit
        if contact_fit:
            self.success_eval_version = "robotwin-p-fitted-lid-v3"
        super().setup_demo(seed, **kwargs)

    def load_actors(self):
        self.base = self.part(
            "case",
            [0, 0, 0.021],
            [([0, 0, 0], [0.042, 0.037, 0.021]), ([0.066, 0, 0], [0.025, 0.018, 0.014])],
            BLUE,
            0.085,
        )
        self.lid = self.part(
            "lid",
            [0, 0, 0.048],
            [([0, 0, 0], [0.044, 0.039, 0.006]), ([0, 0, 0.023], [0.015, 0.014, 0.018])],
            ORANGE,
            0.075,
        )
        if self.contact_fit:
            # A PhysX drive suppresses collisions between its connected actors,
            # even after its stiffness is zero. Keep the two colliders independent.
            body_type = sapien.physx.PhysxRigidDynamicComponent
            self.case_body = self.base.actor.find_component_by_type(body_type)
            self.lid_body = self.lid.actor.find_component_by_type(body_type)
        else:
            self.drive = self.scene.create_drive(
                self.base.actor, sapien.Pose([0, 0, 0.027]), self.lid.actor, sapien.Pose()
            )
        self.stiffness = self.rng.uniform(390, 510)
        self.configure_fit(True)
        outline(self, self.point(-0.15, -0.07, 0)[:2], [0.057, 0.052], self.point(0, 0, 0.001)[2])

    def configure_fit(self, fitted):
        self.fitted = fitted
        if self.contact_fit:
            return
        for axis in ("x", "y", "z"):
            getattr(self.drive, "set_drive_property_" + axis)(
                self.stiffness if fitted else 0, 2.0 if fitted else 0, 4.0
            )

    def before_physics_step(self):
        if not self.fitted:
            return
        case_pose, lid_pose = self.base.get_pose(), self.lid.get_pose()
        seat = (case_pose * sapien.Pose([0, 0, 0.027])).p

        # Apply the fit at the seat and lid origin. Damping uses velocities at
        # those points, including rotation about each body's centre of mass.
        def point_velocity(body, pose, point):
            center = (pose * body.cmass_local_pose).p
            return body.linear_velocity + np.cross(body.angular_velocity, point - center)

        slip = point_velocity(self.case_body, case_pose, seat) - point_velocity(
            self.lid_body, lid_pose, lid_pose.p
        )
        force = np.clip(self.stiffness * (seat - lid_pose.p) + 2.0 * slip, -4.0, 4.0)
        self.lid_body.add_force_at_point(force, lid_pose.p)
        self.case_body.add_force_at_point(-force, seat)

    def get_task_state(self):
        return {**super().get_task_state(), "fitted": self.fitted}

    def set_task_state(self, state):
        super().set_task_state(state)
        if "fitted" in state:
            self.configure_fit(state["fitted"])
        else:
            # Older snapshots only stored the hold counter. Match the physical latch.
            self.configure_fit(self._seated())

    def _seated(self):
        seat = self.base.get_pose() * sapien.Pose([0, 0, 0.027])
        return bool(np.linalg.norm(seat.p - self.lid.get_pose().p) < 0.014)

    def after_step(self):
        near = self._seated()
        if near != self.fitted:
            self.configure_fit(near)
        super().after_step()

    def _rubric(self):
        return dict(
            lid_in_target=self.in_outline("lid", [-0.15, -0.07], [0.057, 0.052]),
            lid_removed=not self.fitted and not self.check_actors_contact("lid", "case"),
            lid_supported=self.supported("lid"),
            case_on_table=self.supported("case"),
            case_in_place=bool(np.all(np.abs(self.base.get_pose().p[:2] - self.xy) < 0.047)),
            case_upright=bool(self.base.get_pose().to_transformation_matrix()[2, 2] > 0.97),
            released=self.released(),
            stationary=self.stationary("lid") and self.stationary("case"),
        )


class PassageBar(PlanningCalibration):
    def load_actors(self):
        self.tunnel(self.rng.uniform(0.032, 0.038), 0.168, 0.062, 0.009)
        self.bar = self.part(
            "bar", [0, -0.096, 0.014], [([0, 0, 0], [0.060, 0.014, 0.014])], ORANGE, 0.075
        )

    def _rubric(self):
        return dict(
            in_passage=self.fits_compartment(
                "bar", [-self.tunnel_half_width, 0, 0], [self.tunnel_half_width, 0.168, 0.058]
            ),
            supported=self.supported("bar"),
            released=self.released(),
            stationary=self.stationary("bar"),
        )


class DeepBinOrder(PlanningCalibration):
    def load_actors(self):
        self.tunnel(0.047, 0.146, 0.054, 0.012)
        for s in (-1, 1):
            self.add_barrier(f"inner_wall_{s}", s * 0.036, 0.106, 0.023, [0.011, 0.040, 0.023])
        flip = self.layout_rng.choice([-1, 1])
        self.small = self.part(
            "small", [flip * 0.075, -0.09, 0.018], [([0, 0, 0], [0.018] * 3)], GREEN, 0.045
        )
        self.large = self.part(
            "large",
            [-flip * 0.075, -0.09, 0.020],
            [([0, 0, 0], [0.040, 0.022, 0.020])],
            ORANGE,
            0.085,
        )

    def _rubric(self):
        return dict(
            small_at_back=self.fits_compartment("small", [-0.025, 0.066, 0], [0.025, 0.146, 0.050]),
            large_at_front=self.fits_compartment("large", [-0.047, 0, 0], [0.047, 0.066, 0.050]),
            supported=self.supported("small") and self.supported("large"),
            released=self.released(),
            stationary=self.stationary("large") and self.stationary("small"),
        )
