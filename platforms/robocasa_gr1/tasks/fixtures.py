"""Shared scenes for Rebind and order-sensitive Composition."""

import numpy as np
import yaml
from robocasa.environments.tabletop.tabletop import (
    FIXTURES,
    FixtureType,
    SceneRegistry,
    Tabletop,
    initialize_fixture,
    load_style_config,
)

from .catalog import HOME, OBJECTS, specification
from .common import HistoryMixin, closed, fixture_inside, has_upward_contact


class SharedFixtureTask(HistoryMixin, Tabletop):
    VALID_LAYOUTS = [0]

    def __init__(self, *args, variant="A", **kwargs):
        if variant not in ("A", "B"):
            raise ValueError("variant must be A or B")
        self.variant = variant
        self.spec = specification(type(self).__name__)
        super().__init__(
            *args,
            distractor_config=None,
            use_distractors=False,
            obj_registries=["objaverse"],
            **kwargs,
        )

    def _get_distractor_fixture_cfgs(self):
        with open(SceneRegistry.get_style_path(self.style_id)) as f:
            style = yaml.safe_load(f)
        result = []
        kinds = self.spec["destinations"]
        for i, kind in enumerate(kinds):
            cfg = dict(
                name="xsteer_" + kind,
                type={"cabinet": "single_cabinet"}.get(kind, kind),
                size={
                    "drawer": [0.45, 0.30, 0.25],
                    "cabinet": [0.30, 0.30, 0.48],
                    "microwave": [0.35, 0.4, 0.3],
                }[kind],
                placement=dict(
                    fixture="table_main_group",
                    pos=((-0.65 if i == 0 else 0.65) if len(kinds) > 1 else 0.3, 0.4),
                    size=[0, 0],
                    rotation=0,
                    margin=0,
                ),
            )
            cfg = {**load_style_config(style, cfg), **cfg}
            cfg["type"] = FIXTURES[cfg["type"]]
            fixture = initialize_fixture(cfg, [], rng=self.rng)
            result.append({**cfg, "model": fixture, "type": "fixture"})
        return result

    def _setup_table_references(self):
        super()._setup_table_references()
        self.counter = self.register_fixture_ref(
            "counter", dict(id=FixtureType.COUNTER, size=(0.45, 0.55))
        )
        self.init_robot_base_pos = self.counter
        self.targets = {k: self.fixtures["xsteer_" + k] for k in self.spec["destinations"]}

    def _get_obj_cfgs(self):
        # Leave the back of the counter clear for the fixture doors and drawer.
        composition = self.spec["split"] == "composition"
        source_x = (-0.60, -0.15) if len(self.targets) == 1 else (-0.22, 0.22)
        return [
            dict(
                name=obj,
                obj_groups=OBJECTS[obj],
                graspable=True,
                object_scale={
                    "cup": 1.1,
                    "can": 1.2,
                    "bottle": 1.1,
                    "wine": 1.0,
                    "potato": 1.0,
                    "milk": 1.0,
                }[obj],
                placement=dict(
                    fixture=self.counter,
                    size=(0.13, 0.08) if composition else (0.10, 0.06),
                    pos=(
                        source_x[i] if composition else 0,
                        -0.75 if composition else -0.35,
                    ),
                    rotation=0,
                    ensure_object_boundary_in_range=False,
                ),
            )
            for i, obj in enumerate(self.spec["objects"])
        ]

    def _reset_internal(self):
        if not self.deterministic_reset:
            self._sample_open_fixture_scene()
        super()._reset_internal()

    def _sample_open_fixture_scene(self):
        data = self.sim.data
        doors = [joint for fixture in self.targets.values() for joint in fixture.joints]
        closed_positions = np.array([data.get_joint_qpos(joint) for joint in doors])
        for fixture in self.targets.values():
            fixture.set_door_state(min=0.95, max=0.95, env=self, rng=self.rng)
        open_positions = np.array([data.get_joint_qpos(joint) for joint in doors])
        self.sim.forward()

        for _ in range(5):
            self.object_placements = self.placement_initializer.sample(
                placed_objects=self.fxtr_placements
            )
            for position, rotation, obj in self.object_placements.values():
                data.set_joint_qpos(obj.joints[0], np.r_[position, rotation])
            self._clear_of_swing = True
            for fraction in np.linspace(1, 0, 13):
                for joint, qpos in zip(
                    doors,
                    closed_positions + fraction * (open_positions - closed_positions),
                    strict=True,
                ):
                    data.set_joint_qpos(joint, qpos)
                self.sim.forward()
                if any(
                    self.check_contact(obj, fixture)
                    for obj in self.objects.values()
                    for fixture in self.targets.values()
                ):
                    self._clear_of_swing = False
                    break
            for joint, qpos in zip(doors, open_positions, strict=True):
                data.set_joint_qpos(joint, qpos)
            self.sim.forward()
            if self._clear_of_swing:
                break

    def reset_issues(self):
        issues = []
        if not self._clear_of_swing:
            issues.append("sampled objects intersect the fixture swing")
        for name in self.spec["objects"]:
            position, _, obj = self.object_placements[name]
            body = self.obj_body_id[name]
            if not has_upward_contact(self, obj, self.counter):
                issues.append(f"{name} has no counter support")
            if np.linalg.norm(self.sim.data.body_xpos[body] - position) > 0.05:
                issues.append(f"{name} moved more than 5 cm from its sampled position")
            if self.sim.data.body_xmat[body, 8] < 0.8:
                issues.append(f"{name} tipped over")
            if any(self.check_contact(obj, fixture) for fixture in self.targets.values()):
                issues.append(f"{name} contacts a target fixture")
        return issues

    @property
    def reset_visible_objects(self):
        return self.spec["objects"]

    def active_events(self):
        events = []
        for obj in self.spec["objects"]:
            if fixture_inside(self, obj, HOME[obj]):
                events.append("place_" + obj)
        events.extend("close_" + k for k in self.targets if closed(self, k))
        return events

    def _check_success(self):
        if self.spec["split"] == "rebind":
            goal, other = self.spec["destinations"][:: 1 if self.variant == "A" else -1]
            obj = self.spec["objects"][0]
            return bool(
                fixture_inside(self, obj, goal)
                and closed(self, goal)
                and not (fixture_inside(self, obj, other) and closed(self, other))
            )
        return bool(
            self.monitor
            and self.monitor.complete
            and all(fixture_inside(self, o, HOME[o]) for o in self.spec["objects"])
            and all(closed(self, k) for k in self.targets)
        )
