"""Shared recovery scene helpers; success predicates remain task-specific."""

import math

import numpy as np
import sapien
from envs._base_task import Base_Task


def scaled_asset(env, name, modelname, pose, factors, model_id=0, static=False):
    """Scale an upstream mesh consistently without modifying the shared asset files."""
    import json
    from pathlib import Path

    from envs.utils.actor_utils import Actor
    from envs.utils.create_actor import get_glb_or_obj_file

    directory = Path("assets/objects") / modelname
    metadata = json.loads((directory / f"model_data{model_id}.json").read_text())
    scale = np.asarray(metadata["scale"]) * factors
    metadata["scale"] = scale.tolist()
    builder = env.scene.create_actor_builder()
    builder.add_multiple_convex_collisions_from_file(
        filename=str(get_glb_or_obj_file(directory / "collision", model_id)), scale=scale
    )
    builder.add_visual_from_file(
        filename=str(get_glb_or_obj_file(directory / "visual", model_id)), scale=scale
    )
    builder.set_initial_pose(pose)
    entity = builder.build_static(name=name) if static else builder.build(name=name)
    return Actor(entity, metadata)


def bounds(actor):
    """Eight world-space corners of the asset's documented local bounding box."""
    center = np.asarray(actor.config["center"]) * actor.config["scale"]
    half = np.asarray(actor.config["extents"]) * actor.config["scale"] / 2
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    pose = actor.get_pose().to_transformation_matrix()
    return (center + signs * half) @ pose[:3, :3].T + pose[:3, 3]


def primitive_box(env, name, position, half, color, static=False):
    from envs.utils import create_box

    actor = create_box(
        env, sapien.Pose(position), half_size=half, color=color, is_static=static, name=name
    )
    # Upstream primitive metadata stores half-size twice. Correct only the
    # bounding extents; keep scale for its grasp and functional point offsets.
    actor.config["extents"] = [2, 2, 2]
    return actor


def open_box(env, name, xy, inner_size, wall_height=0.115, color=(0.3, 0.6, 0.8)):
    """Five separate box colliders preserve the real cavity; no convex hull fill."""
    from envs.utils.actor_utils import Actor

    x, y = np.asarray(inner_size) / 2
    wall = 0.005
    builder = env.scene.create_actor_builder()
    material = sapien.render.RenderMaterial(base_color=[*color, 1])
    parts = [([0, 0, -0.003], [x + wall, y + wall, 0.003])]
    for sign in (-1, 1):
        parts.extend(
            [
                (
                    [sign * (x + wall / 2), 0, wall_height / 2],
                    [wall / 2, y + wall, wall_height / 2],
                ),
                ([0, sign * (y + wall / 2), wall_height / 2], [x, wall / 2, wall_height / 2]),
            ]
        )
    for position, half in parts:
        builder.add_box_collision(pose=sapien.Pose(position), half_size=half)
        builder.add_box_visual(pose=sapien.Pose(position), half_size=half, material=material)
    builder.set_initial_pose(sapien.Pose([*xy, 0.746 + env.table_z_bias]))
    entity = builder.build_static(name=name)
    return Actor(
        entity,
        {
            "center": [0, 0, wall_height / 2],
            "extents": [2 * (x + wall), 2 * (y + wall), wall_height],
            "scale": [1, 1, 1],
        },
    )


class RecoveryTask(Base_Task):
    success_hold_seconds = 1.0

    @property
    def success_hold_ticks(self):
        return math.ceil(self.success_hold_seconds / self.scene.get_timestep())

    def robot_touching(self, actor_name):
        if not hasattr(self, "_robot_link_names"):
            self._robot_link_names = {
                link.name
                for entity in (self.robot.left_entity, self.robot.right_entity)
                for link in entity.get_links()
            }
        return any(
            actor_name in (names := {body.entity.name for body in contact.bodies})
            and names.intersection(self._robot_link_names)
            and self.touching(contact)
            for contact in self.scene.get_contacts()
        )

    @staticmethod
    def touching(contact):
        """PhysX also reports separated pairs inside its contact-generation margin."""
        return any(point.separation <= 0.0005 for point in contact.points)

    def check_actors_contact(self, actor1, actor2):
        names = {actor1, actor2}
        return any(
            {body.entity.name for body in contact.bodies} == names and self.touching(contact)
            for contact in self.scene.get_contacts()
        )

    def stationary(self, name):
        body = self.dynamic_objects[name].actor.find_component_by_type(
            sapien.physx.PhysxRigidDynamicComponent
        )
        return bool(
            np.linalg.norm(body.linear_velocity) < 0.015
            and np.linalg.norm(body.angular_velocity) < 0.15
        )

    def released(self):
        return all(not self.robot_touching(name) for name in self.dynamic_objects)

    def check_success(self):
        return all(self.rubric().values())

    def rubric(self):
        return {
            **self._rubric(),
            "success_held_one_second": getattr(self, "success_ticks", 0) >= self.success_hold_ticks,
        }

    def after_step(self):
        self.success_ticks = (
            getattr(self, "success_ticks", 0) + 1 if all(self._rubric().values()) else 0
        )

    def get_task_state(self):
        return {"success_ticks": getattr(self, "success_ticks", 0)}

    def set_task_state(self, state):
        self.success_ticks = state.get("success_ticks", 0)


class ExecutionTask(RecoveryTask):
    """Privileged physical events, latched until their affected subgoal is regained."""

    def after_step(self):
        rubric = self._rubric()
        self.success_ticks = getattr(self, "success_ticks", 0) + 1 if all(rubric.values()) else 0
        self.event_tick = getattr(self, "event_tick", 0) + 1
        failure, recovered = self.execution_event(rubric)
        previous = getattr(self, "pending_failure", None)
        if previous is None and failure:
            self.pending_failure = failure
            self._record("failure", failure)
        elif previous and recovered and not failure:
            self.pending_failure = None
            self._record("recovery", previous)

    def _record(self, kind, failure):
        if not hasattr(self, "execution_events"):
            self.execution_events = []
        self.execution_events.append({"event": kind, "failure": failure, "tick": self.event_tick})

    def get_task_state(self):
        return {
            **super().get_task_state(),
            "event_tick": getattr(self, "event_tick", 0),
            "pending_failure": getattr(self, "pending_failure", None),
            "execution_events": list(getattr(self, "execution_events", [])),
        }

    def set_task_state(self, state):
        super().set_task_state(state)
        self.event_tick = state.get("event_tick", 0)
        self.pending_failure = state.get("pending_failure")
        self.execution_events = list(state.get("execution_events", []))
