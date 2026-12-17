"""Motion RT-MOT-010: lift the container over a low wall onto the plate."""

import sapien
from envs.place_container_plate import place_container_plate
from envs.utils import ArmTag, create_actor

from .geometry import bounds
from .motion import MotionMixin

TABLE_Z = 0.74
WALL_HEIGHT = 0.12  # the native 0.10 m lift carries the container into it
WALL_HALF_THICKNESS = 0.008
CARRY_CLEARANCE = 0.05  # guided carry: container bottom this far above the wall top
WALL_FRACTION = 0.4  # wall position from the container's edge toward the plate's edge
RELEASE_OPENING = 0.5  # partial opening frees the rim without sweeping into the wall


class MotionWall(MotionMixin, place_container_plate):
    """Mother task: place_container_plate.
    Change: a low wall between the container and the plate; the native 0.10 m lift and
    lateral carry hits it, so the container must be lifted higher and carried over it.
    Success: native plate goal, stable release, the container crosses the wall plane with
    its bottom above the wall top, and nothing touches the wall.
    """

    def load_actors(self):
        side = -1 if self.variant == "left" else 1
        rng = self.layout_rng
        # Native container region (|x| in [0.2, 0.28], y in [-0.1, 0.05]); its outer part,
        # so the wall fits between container and plate.
        x = side * rng.uniform(0.25, 0.28)
        y = rng.uniform(-0.08, 0.03)
        self.actor_name = "002_bowl"
        self.container_id = int(rng.choice([1, 2, 3, 5]))
        self.container = self.subject = create_actor(
            self,
            pose=sapien.Pose([x, y, TABLE_Z], [0.5, 0.5, 0.5, 0.5]),
            modelname=self.actor_name,
            model_id=self.container_id,
            convex=True,
        )
        # Native plate region: x = +-0.05 +- 0.03 on the container side, y in [-0.15, -0.1];
        # its inner part.
        self.plate_id = 0
        px = side * 0.02 + rng.uniform(-0.01, 0.01)
        self.plate = self.destination = create_actor(
            self,
            pose=sapien.Pose([px, rng.uniform(-0.15, -0.1), TABLE_Z], [0.5, 0.5, 0.5, 0.5]),
            modelname="003_plate",
            scale=[0.025, 0.025, 0.025],
            is_static=True,
            convex=True,
        )
        # The wall stands halfway between the container's near edge and the plate's edge.
        c_lo, c_hi = bounds(self.container)
        p_lo, p_hi = bounds(self.plate)
        near_container = c_lo[0] if side > 0 else c_hi[0]
        near_plate = p_hi[0] if side > 0 else p_lo[0]
        # Nearer the container, leaving the plate side room for the opening fingers.
        self.wall_x = float(near_container + WALL_FRACTION * (near_plate - near_container))
        gap = WALL_FRACTION * abs(near_plate - near_container) - WALL_HALF_THICKNESS
        if gap < 0.02:
            raise ValueError(f"Wall clearance {gap:.3f} m is below 0.02 m")
        self.wall_top = TABLE_Z + WALL_HEIGHT
        self.obstacles = []
        self.barrier(
            [self.wall_x - WALL_HALF_THICKNESS, -0.32, TABLE_Z - 0.005],
            [self.wall_x + WALL_HALF_THICKNESS, 0.12, self.wall_top],
        )
        # Route check: when the held container crosses the wall plane, its bottom is above it.
        self.crossing_plane = (0, self.wall_x)
        self.passage = (2, self.wall_top, 1)
        self.finish_scene()

    def native_success(self):
        return bool(place_container_plate.check_success(self))

    def target_region(self):
        return True  # Native plate tolerance is retained.

    def play_once(self, direct=False):
        arm = ArmTag("right" if self.variant == "right" else "left")
        self.move(
            self.grasp_actor(
                self.container,
                arm_tag=arm,
                contact_point_id=[0, 2][int(arm == "left")],
                pre_grasp_dis=0.1,
            )
        )
        if direct:
            # Native motion: 0.10 m lift, then the planner's default carry to the plate.
            self.move(self.move_by_displacement(arm, z=0.1, move_axis="arm"))
            self.plan_direct_carry()
            self.move(
                self.place_actor(
                    self.container,
                    target_pose=self.plate.get_functional_point(0),
                    arm_tag=arm,
                    functional_point_id=0,
                    pre_dis=0.12,
                    dis=0.03,
                )
            )
        else:
            # Same primitives with a larger lift: up past the wall top, over, then down.
            lift = self.wall_top + CARRY_CLEARANCE - bounds(self.container)[0][2]
            self.move(self.move_by_displacement(arm, z=float(lift), move_axis="arm"))
            p = self.subject.get_pose().p.copy()
            p[:2] = self.plate.get_pose().p[:2]
            self.move_subject(arm, p)
            # Release just above the plate rim and let it settle, like the native place
            # (which opens 3 cm above the plate centre); pressing onto the rim stores
            # penetration that throws the bowl when the fingers open.
            drop = bounds(self.plate)[1][2] + 0.015 - bounds(self.container)[0][2]
            self.move(self.move_by_displacement(arm, z=float(drop)))
            # Open only enough to free the rim, back off along the arm axis (as the native
            # retreat does), rise above the wall top, then finish opening.
            self.move(self.open_gripper(arm, pos=RELEASE_OPENING))
            self.move(self.move_by_displacement(arm, z=0.08, move_axis="arm"))
            self.move(self.move_by_displacement(arm, z=0.1))
            self.move(self.open_gripper(arm))
            return self._finish(arm)
        self.move(self.move_by_displacement(arm, z=0.08, move_axis="arm"))
        return self._finish(arm)

    def _finish(self, arm):
        self.info["info"] = {
            "{A}": f"003_plate/base{self.plate_id}",
            "{B}": f"{self.actor_name}/base{self.container_id}",
            "{a}": str(arm),
        }
        return self.info


TASK_CLASSES = {"Motion_place_container_plate": MotionWall}
