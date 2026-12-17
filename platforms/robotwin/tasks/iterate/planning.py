"""Physics-based tasks and evaluator-only observations for Basic planning recovery."""

import numpy as np
import sapien
from envs.utils.actor_utils import Actor

from .common import RecoveryTask, primitive_box


class PlanningTask(RecoveryTask):
    report_final_success = True
    success_eval_version = "robotwin-p-success-v2"
    strategies: tuple[str, str]

    def setup_demo(self, condition="changed", variant=None, layout_seed=None, **kwargs):
        if condition not in ("nominal", "changed") or variant not in (None, *self.strategies):
            raise ValueError((condition, variant))
        self.condition = condition
        # Sampling is independent of unrelated scene randomization and reset order.
        rng = np.random.default_rng(kwargs["seed"])
        sampled = str(rng.choice(self.strategies))
        self.variant = variant or sampled
        layout = rng if layout_seed is None else np.random.default_rng(layout_seed)
        self.xy = layout.uniform(-0.004, 0.004, 2)
        self.events = []
        self.pending_failure = False
        self.tick = 0
        self.near_grasp = False
        self.grip_ticks = [0, 0]
        self._init_task_env_(**kwargs)

    def after_step(self):
        super().after_step()
        self.tick += 1
        if self.pending_failure:
            if self.stage_recovered() and not self.failed():
                self.events.append(("recovery", self.tick))
                self.pending_failure = False
        elif self.failed():
            self.events.append(("failure", self.tick))
            self.pending_failure = True

    def get_task_state(self):
        return {
            **super().get_task_state(),
            "tick": self.tick,
            "events": list(self.events),
            "pending_failure": self.pending_failure,
            "near_grasp": self.near_grasp,
            "grip_ticks": self.grip_ticks.copy(),
        }

    def set_task_state(self, state):
        super().set_task_state(state)
        for key in ("tick", "pending_failure", "near_grasp"):
            setattr(self, key, state[key])
        self.events = list(state["events"])
        self.grip_ticks = list(state["grip_ticks"])

    def failure_events(self):
        return [
            {"event": "strategy_failed", "tick": t} for kind, t in self.events if kind == "failure"
        ]

    def recovery_events(self):
        return [
            {"event": "strategy_recovered", "tick": t}
            for kind, t in self.events
            if kind == "recovery"
        ]

    def subgoal_status(self):
        return self._rubric()

    def unrecoverable(self):
        return any(actor.get_pose().p[2] < 0.70 for actor in self.dynamic_objects.values())

    def loaded_contact(self, obstacle, others=()):
        for contact in self.scene.get_contacts():
            names = [body.entity.name for body in contact.bodies]
            if obstacle in names and any(
                n in others or n.startswith(("fl_", "fr_")) for n in names
            ):
                if any(np.linalg.norm(p.impulse) > 1e-5 for p in contact.points):
                    return True
        return False


class LinearMechanism(PlanningTask):
    success_eval_version = "robotwin-p-success-v2.1"

    def load_actors(self):
        door = self.strategies[0] == "left"
        self.axis = np.array([1.0, 0, 0] if door else [0, 1.0, 0])
        self.sign = -1 if self.variant == "left" or self.variant == "pull" else 1
        self.threshold = 0.09 if door else 0.03
        travel = 0.125 if door else 0.055
        origin = np.r_[self.xy + [-0.13, -0.04], 0.84]
        builder = self.scene.create_articulation_builder()
        root = builder.create_link_builder()
        root.set_name("housing")
        slider = builder.create_link_builder(root)
        slider.set_name("slider")
        slider.set_joint_name("slide")
        q = [1, 0, 0, 0] if door else [2**-0.5, 0, 0, 2**-0.5]
        frame = sapien.Pose(q=q)
        limits = sorted([0.0, self.sign * travel])
        slider.set_joint_properties("prismatic", [limits], frame, frame, friction=0.15, damping=0.5)
        parts = [(root, [0, 0.08, -0.049], [0.17 if door else 0.045, 0.025, 0.05])]
        if door:
            # The front panel covers the opening between two fixed cabinet sides.
            for x in (-0.077, 0.077):
                parts.append((root, [x, 0.085, -0.018], [0.005, 0.038, 0.073]))
            parts.extend(
                [
                    (root, [0, 0.085, 0.052], [0.082, 0.038, 0.004]),
                    (root, [0, 0.085, -0.089], [0.082, 0.038, 0.009]),
                    (slider, [0, 0.035, -0.012], [0.074, 0.008, 0.05]),
                ]
            )
        parts.extend(
            [
                (slider, [0, 0.015, 0], [0.008, 0.026, 0.008]),
                (slider, [0, -0.024, 0], [0.018, 0.013, 0.015]),
            ]
        )
        for link, pos, half in parts:
            pose = sapien.Pose(pos)
            color = [0.4, 0.5, 0.6, 1] if link is root else [0.8, 0.44, 0.2, 1]
            link.add_box_collision(pose=pose, half_size=half, density=400)
            link.add_box_visual(
                pose=pose, half_size=half, material=sapien.render.RenderMaterial(base_color=color)
            )
        builder.set_initial_pose(sapien.Pose(origin))
        self.mechanism = builder.build(fix_root_link=True)
        self.mechanism.set_qpos([0.0])
        self.handle = Actor(self.mechanism.find_link_by_name("slider").entity, {})
        self.dynamic_objects = {}
        self.scene_objects = {
            "slider": self.handle,
            "housing": Actor(self.mechanism.find_link_by_name("housing").entity, {}),
        }

    def subgoal_status(self):
        key = "open" if self.strategies[0] == "left" else "activated"
        return {"moving_open": self.stage_recovered(), key: self._rubric()["actuated"]}

    def displacement(self):
        return float(self.sign * self.mechanism.get_qpos()[0])

    def _rubric(self):
        travel = self.displacement()
        velocity = self.sign * float(self.mechanism.get_qvel()[0])
        end_stop = max(self.sign * self.mechanism.get_qlimits()[0])
        # PhysX may report an outward velocity even while the hard limit clamps qpos.
        if travel >= end_stop - 1e-7:
            velocity = min(velocity, 0.0)
        return {
            "actuated": travel >= self.threshold,
            "stationary": abs(velocity) < 0.015,
        }

    def stage_recovered(self):
        return self.displacement() >= self.threshold / 2

    def failed(self):
        cap = self.handle.get_pose().p + [0, -0.024, 0]
        stalled = False
        for i, arm in enumerate(("left", "right")):
            closed = getattr(self.robot, f"is_{arm}_gripper_close")()
            tcp = np.asarray(getattr(self.robot, f"get_{arm}_tcp_pose")()[:3])
            offset = tcp - cap
            # Require a closed grasp near the cap before counting a loaded stroke.
            if not closed or np.linalg.norm(offset) > 0.065:
                self.grip_ticks[i] = 0
            elif self.grip_ticks[i] or np.linalg.norm(offset) < 0.012:
                self.grip_ticks[i] += 1
            if self.grip_ticks[i] > 125:
                stalled |= self.sign * np.dot(offset, self.axis) < -0.01
        if max(self.grip_ticks) <= 125 or self.displacement() >= self.threshold / 2:
            return False
        if stalled:
            return True
        # PhysX reports the impulse on the first body of the contact pair.
        total = 0.0
        for contact in self.scene.get_contacts():
            a, b = [body.entity.name for body in contact.bodies]
            if "slider" in (a, b) and any(n.startswith(("fl_", "fr_")) for n in (a, b)):
                for point in contact.points:
                    total += (1 if a == "slider" else -1) * np.dot(point.impulse, self.axis)
        return self.displacement() < 0.002 and total * self.sign < -0.012


class SlidingCabinet(LinearMechanism):
    strategies = ("left", "right")


class PushPullSwitch(LinearMechanism):
    strategies = ("push", "pull")


class Pickup(PlanningTask):
    def _rubric(self):
        contact = any(
            all(self.check_actors_contact(self.item.get_name(), f"{arm}_link{i}") for i in (7, 8))
            for arm in ("fl", "fr")
        )
        return {"held": contact, "lifted": float(self.item.get_pose().p[2]) > self.rest_z + 0.05}

    def rubric(self):
        # Count uninterrupted support during deceleration as part of the hold.
        return {**super().rubric(), "stationary": self.stationary(self.item.get_name())}

    def stage_recovered(self):
        return all(self._rubric().values())


class WallGrasp(Pickup):
    strategies = ("x", "y")

    def load_actors(self):
        self.rest_z = 0.765
        xy = self.xy + [-0.14, -0.08]
        self.item = primitive_box(self, "block", [*xy, self.rest_z], [0.025] * 3, [0.84, 0.3, 0.18])
        self.item.set_mass(0.05)
        self.dynamic_objects = {"block": self.item}
        self.scene_objects = dict(self.dynamic_objects)
        if self.condition == "changed":
            along_x = self.variant == "x"
            offset = [0.064, 0] if along_x else [0, 0.064]
            half = [0.01, 0.09, 0.027] if along_x else [0.09, 0.01, 0.027]
            self.scene_objects["grasp_wall"] = primitive_box(
                self, "grasp_wall", [*(xy + offset), 0.767], half, [0.3, 0.4, 0.68], static=True
            )

    def failed(self):
        return self.loaded_contact("grasp_wall")


class CardPickup(Pickup):
    strategies = ("direct", "edge")

    def load_actors(self):
        xy = self.xy + [-0.14, -0.10]
        half_z = 0.009 if self.condition == "nominal" else 0.001
        self.surface_z = 0.84
        self.edge_y = xy[1] - 0.085
        surface = primitive_box(
            self, "worktop", [*xy, 0.79], [0.125, 0.085, 0.05], [0.4, 0.46, 0.48], static=True
        )
        # Fixed lips on the worktop prevent fingertips from slipping below a flush card.
        lips = {}
        for sign in (-1, 1):
            name = f"worktop_lip_{sign}"
            lips[name] = primitive_box(
                self,
                name,
                [xy[0] + sign * 0.055, xy[1], self.surface_z + 0.004],
                [0.023, 0.085, 0.004],
                [0.4, 0.46, 0.48],
                static=True,
            )
        self.rest_z = self.surface_z + half_z
        self.item = primitive_box(
            self, "card", [*xy, self.rest_z], [0.025, 0.044, half_z], [0.84, 0.42, 0.15]
        )
        self.item.set_mass(0.014)
        self.dynamic_objects = {"card": self.item}
        self.scene_objects = {**self.dynamic_objects, "worktop": surface, **lips}

    def subgoal_status(self):
        return {
            **self._rubric(),
            "overhang": float(self.item.get_pose().p[1]) - 0.044 < self.edge_y,
        }

    def failed(self):
        for arm in ("left", "right"):
            tcp = np.asarray(getattr(self.robot, f"get_{arm}_tcp_pose")()[:3])
            p = self.item.get_pose().p
            if (
                getattr(self.robot, f"is_{arm}_gripper_close")()
                and np.linalg.norm(tcp[:2] - p[:2]) < 0.035
            ):
                if abs(tcp[2] - p[2]) < 0.05:
                    self.near_grasp = True
                elif self.near_grasp and tcp[2] > p[2] + 0.060 and p[2] < self.rest_z + 0.015:
                    self.near_grasp = False
                    return True
        return False
