"""Spatial, Rebind and Motion variants with bound native pick-and-place goals."""

import numpy as np
from robocasa.environments.kitchen.atomic.kitchen_coffee import CoffeeSetupMug
from robocasa.environments.kitchen.atomic.kitchen_pick_place import (
    PickPlaceCounterToCabinet,
    PickPlaceCounterToStove,
    PickPlaceDrawerToCounter,
    PickPlaceSinkToCounter,
)
from robocasa.environments.kitchen.kitchen import Kitchen
from robocasa.models.fixtures import FixtureType as FT
from robocasa.utils import object_utils as OU
from robosuite.utils.camera_utils import get_camera_extrinsic_matrix
from robosuite.utils.mjcf_utils import new_body, new_geom

from ..proposal_catalog import PROPOSALS
from .common import (
    SettledReset,
    footprint,
    geoms,
    mesh,
    pose,
    region_point,
    sink_to_counter_placement,
    solve_placement,
)

SPATIAL = {
    "PickPlaceCounterToCabinet_spatial_two_mugs_left_right": dict(
        mother=PickPlaceCounterToCabinet,
        category="mug",
        count=2,
        source="counter",
        goal="cab",
        choices=("left", "right"),
    ),
    "PickPlaceCounterToCabinet_spatial_three_bowls_middle": dict(
        mother=PickPlaceCounterToCabinet,
        category="bowl",
        count=3,
        source="counter",
        goal="cab",
        choices=("middle", "leftmost"),
    ),
    "PickPlaceSinkToCounter_spatial_two_apples_front_back": dict(
        mother=PickPlaceSinkToCounter,
        category="apple",
        count=2,
        source="sink",
        goal="counter",
        choices=("near", "far"),
    ),
    "PickPlaceDrawerToCounter_spatial_two_spoons_left_right": dict(
        mother=PickPlaceDrawerToCounter,
        category="spoon",
        count=2,
        source="drawer",
        goal="counter",
        choices=("left", "right"),
    ),
    "PickPlaceSinkToCounter_spatial_unnamed_counter_region": dict(
        mother=PickPlaceSinkToCounter,
        category="mug",
        count=1,
        source="sink",
        goal="region",
        choices=("between", "left_of"),
    ),
}
REBIND = {
    "robocasa_rebind_mug_cabinet_to_drawer": dict(
        mother=PickPlaceCounterToCabinet,
        category="mug",
        goals=("drawer", "cab"),
        source_y=0.23,
    ),
    "robocasa_rebind_bowl_cabinet_to_sink": dict(
        mother=PickPlaceCounterToCabinet, category="bowl", goals=("sink", "cab")
    ),
    "robocasa_rebind_plate_cabinet_to_microwave": dict(
        mother=PickPlaceCounterToCabinet, category="plate", goals=("microwave", "cab")
    ),
    "robocasa_rebind_pan_stove_to_sink": dict(
        mother=PickPlaceCounterToStove, category="apple", goals=("sink", "stove")
    ),
    "robocasa_rebind_mug_coffee_to_cabinet": dict(
        mother=CoffeeSetupMug, category="mug", goals=("cab", "coffee")
    ),
}
MOTION = {
    "PickPlaceCounterToCabinet_motion_raised_mug": dict(
        mother=PickPlaceCounterToCabinet,
        category="mug",
        goal="cab",
        source="counter",
        change="raised",
    ),
    "PickPlaceCounterToCabinet_motion_sideways_mug": dict(
        mother=PickPlaceCounterToCabinet,
        category="mug",
        goal="cab",
        source="counter",
        change="sideways",
    ),
    "PickPlaceCounterToCabinet_motion_cabinet_detour": dict(
        mother=PickPlaceCounterToCabinet,
        category="bowl",
        goal="cab",
        source="counter",
        change="detour",
    ),
    "PickPlaceDrawerToCounter_motion_drawer_over_rail": dict(
        mother=PickPlaceDrawerToCounter,
        category="spoon",
        goal="counter",
        source="drawer",
        change="rail",
    ),
    "PickPlaceCounterToStove_motion_stove_detour": dict(
        mother=PickPlaceCounterToStove,
        category="apple",
        goal="stove",
        source="counter",
        change="detour",
    ),
}
# These collision meshes belong to the handle of the fixed objaverse mug_1.
HANDLE_MESHES = {f"mug_collision_mesh_{index}" for index in (9, 11, 13, 14)}

TYPES = dict(
    cab=FT.CABINET,
    drawer=FT.TOP_DRAWER,
    sink=FT.SINK,
    stove=FT.STOVE,
    microwave=FT.MICROWAVE,
    coffee=FT.COFFEE_MACHINE,
)


class ProposalPlacement(SettledReset):
    spec = {}
    split = ""

    def __init__(self, choice=None, **kwargs):
        choices = self.spec.get("choices", self.spec.get("goals", ("default",)))
        self.choice = choice or choices[0]
        if self.choice not in choices:
            raise ValueError(f"choice must be one of {choices}")
        self.target_name = "obj"
        self._ready = False
        self.reset_task_history()
        self._goal = self.choice if self.split == "rebind" else self.spec["goal"]
        # Explicit review scene preset; callers may override for broader audits.
        if not any(kwargs.get(k) is not None for k in ("layout_ids", "layout_and_style_ids")):
            kwargs["layout_ids"] = [1]
        if not any(kwargs.get(k) is not None for k in ("style_ids", "layout_and_style_ids")):
            kwargs["style_ids"] = [1]
        super().__init__(**kwargs)

    def _setup_kitchen_references(self):
        Kitchen._setup_kitchen_references(self)
        needed = set(self.spec.get("goals", (self.spec.get("goal", "cab"),)))
        needed.add(self.spec.get("source", "counter"))
        needed.discard("counter")
        needed.discard("region")
        if self.spec.get("goal") == "region":
            needed.add("sink")
        anchor_kind = self.spec.get("source")
        if anchor_kind not in TYPES:
            anchor_kind = (
                "coffee" if "coffee" in needed else "stove" if "stove" in needed else "cab"
            )
        anchor = self.get_fixture(TYPES[anchor_kind])
        if anchor is None:
            raise ValueError(f"Missing required fixture {anchor_kind}")
        self.anchor = anchor
        for kind in sorted(needed):
            fixture = anchor if kind == anchor_kind else self.get_fixture(TYPES[kind], ref=anchor)
            if fixture is None:
                raise ValueError(f"Missing required fixture {kind}")
            setattr(self, kind, self.register_fixture_ref(kind, dict(id=fixture)))
        self.counter = self.register_fixture_ref("counter", dict(id=FT.COUNTER, ref=anchor))
        self.init_robot_base_ref = anchor
        if "stove" in needed:
            self.burner = next(iter(self.stove.get_reset_regions(self)))  # diagnostic target

    def _setup_scene(self):
        Kitchen._setup_scene(self)
        for kind in ("cab", "drawer", "microwave"):
            if hasattr(self, kind):
                getattr(self, kind).open_door(env=self, min=1.0, max=1.0)
        if hasattr(self, "sink"):
            self.sink.set_handle_state(mode="off", env=self, rng=self.rng)
        if hasattr(self, "stove"):
            for knob in self.stove.get_knobs_state(env=self):
                self.stove.set_knob_state(self, self.rng, knob, mode="off")

    def _cfg(self, name, category, source, x=0.0, y=0.0, size=("obj", "obj")):
        placement = dict(
            fixture=getattr(self, source), size=size, pos=(0, 0), offset=(x, y), rotation=0
        )
        if source == "counter":
            placement.update(
                pos=("ref", -1.0), sample_region_kwargs=dict(ref=self.anchor), offset=(x, 0.10 + y)
            )
        if source == "drawer":
            placement.update(pos=(0, -0.25))
        return dict(name=name, obj_groups=mesh(category), placement=placement)

    def _get_obj_cfgs(self):
        source = self.spec.get("source", "counter")
        cat = self.spec["category"]
        if self.split == "spatial":
            count = self.spec["count"]
            cfgs = []
            for i in range(count):
                x = (i - (count - 1) / 2) * 0.32
                y = 0
                if source == "sink":
                    x = 0
                    y = (i - (count - 1) / 2) * 0.18
                cfgs.append(self._cfg(f"item{i}", cat, source, x, y))
            if self._goal == "region":
                for name, category, x in (
                    ("left_tray", "tray", -0.395),
                    ("plate", "plate", -0.145),
                    ("between_tray", "tray", 0.115),
                    ("bowl", "bowl", 0.385),
                ):
                    # Give the landmark and tray footprints room to settle independently.
                    cfg = self._cfg(name, category, "counter", x)
                    cfg["placement"].update(
                        sample_region_kwargs=dict(ref=self.anchor, loc="right"),
                        pos=(0, -1.0),
                        offset=(x, 0.03),
                    )
                    if category == "tray":
                        cfg["object_scale"] = 0.85
                    if name != "left_tray":
                        cfg["placement"]["reuse_region_from"] = "left_tray"
                    cfgs.append(cfg)
            elif self.spec["mother"] is PickPlaceSinkToCounter:
                receiving_plate = self._cfg("container", "plate", "counter", x=-0.10)
                receiving_plate["placement"].update(
                    sample_region_kwargs=dict(ref=self.sink, loc="right"), pos=(0, -1.0)
                )
                cfgs.append(receiving_plate)
            return cfgs
        cfg = self._cfg("obj", cat, source, y=self.spec.get("source_y", 0.0))
        change = self.spec.get("change")
        if change == "raised":
            cfg["placement"]["offset"] = (0.0, 0.10, 0.09)
        if change == "sideways":
            cfg["placement"].update(rotation=np.pi / 2, rotation_axis="x")
        if self.spec["mother"] is PickPlaceCounterToStove:
            pan = self._cfg("container", "pan", "stove", size=(0.02, 0.02))
            pan["placement"].update(
                sample_region_kwargs=dict(locs=[self.burner]),
                ensure_object_boundary_in_range=False,
            )
            cfgs = [pan, cfg]
            if self.split == "rebind":
                # The pan's origin is near the bowl center, so center its longer
                # handle-side footprint in the basin rather than centering its origin.
                sink_pan = self._cfg("sink_pan", "pan", "sink", y=0.058, size=(0.02, 0.02))
                sink_pan["placement"]["ensure_object_boundary_in_range"] = False
                basins = self.sink.get_reset_regions(self)
                if len(basins) > 1:
                    sink_pan["reset_region"] = min(basins.values(), key=lambda r: r["offset"][0])
                cfgs.append(sink_pan)
            return cfgs
        return [cfg]

    def get_ep_meta(self):
        row = PROPOSALS[type(self).__name__]
        choices = self.spec.get("choices", self.spec.get("goals", ("default",)))
        lang = row["instruction_a" if self.choice == choices[0] else "instruction_b"]
        return {
            **Kitchen.get_ep_meta(self),
            "lang": lang.split("（")[0],
            "candidate_status": "pending_split_admission_and_policy_pilot",
            "reference_frame": (
                "left/right = fixed center camera x at reset; "
                "near/far = initial robot base distance"
            ),
            "selected_object": self.target_name,
            "choice": self.choice,
        }

    def _after_settle(self):
        if self._goal == "region":
            axis = get_camera_extrinsic_matrix(self.sim, "robot0_agentview_center")[:2, 0]
            self._camera_left = -axis / np.linalg.norm(axis)
            self._reset_plate = pose(self, "plate")[:2]
            self._reset_bowl = pose(self, "bowl")[:2]
            self._reset_plate_edge = max(
                (footprint(self, "plate") - self._reset_plate) @ self._camera_left
            )
        if self.split == "spatial":
            names = [f"item{i}" for i in range(self.spec["count"])]
            if self.choice in ("near", "far"):
                names.sort(
                    key=lambda n: np.linalg.norm(
                        pose(self, n)[:2] - np.asarray(self.init_robot_base_pos)[:2]
                    )
                )
            else:
                cam = np.linalg.inv(
                    get_camera_extrinsic_matrix(self.sim, "robot0_agentview_center")
                )
                names.sort(key=lambda n: (cam @ np.r_[pose(self, n)[:3], 1])[0])
            index = (
                -1
                if self.choice in ("right", "far")
                else len(names) // 2
                if self.choice == "middle"
                else 0
            )
            self.target_name = names[index]
        self.reset_task_history()
        if self.spec.get("change") in ("detour", "rail"):
            self._collision_geoms = self._motion_collision_geoms()
        if self.spec.get("change") == "sideways":
            self._handle_geoms = self.handle_geoms()
            if len(self._handle_geoms) != len(HANDLE_MESHES):
                raise ValueError("Sideways mug requires the four mug_1 handle collision meshes")

    def reset_task_history(self):
        self._barrier_hit = False
        self._handle_grasp = False

    def get_task_history(self):
        return dict(barrier_hit=self._barrier_hit, handle_grasp=self._handle_grasp)

    def set_task_history(self, state):
        self._barrier_hit = state["barrier_hit"]
        self._handle_grasp = state["handle_grasp"]

    def _region_matches(self):
        center = pose(self, self.target_name)[:2]
        plate = self._reset_plate
        bowl = self._reset_bowl
        left = self._camera_left
        plate_edge = self._reset_plate_edge
        offset = center - plate
        past_left_edge = offset @ left - plate_edge
        if self.choice == "left_of":
            return past_left_edge > 0 and np.linalg.norm(offset) <= plate_edge + 0.28

        segment = bowl - plate
        gap = np.linalg.norm(segment)
        if gap == 0:
            return False
        along = offset @ segment / gap
        lateral = np.linalg.norm(offset - along * segment / gap)
        return past_left_edge <= 0 and 0 < along < gap and lateral <= gap / 3

    def goal_containers(self):
        if self._goal == "region":
            return (
                ("between_tray", "left_tray")
                if self.choice == "between"
                else ("left_tray", "between_tray")
            )
        if self.spec["mother"] is PickPlaceCounterToStove:
            return ("sink_pan" if self._goal == "sink" else "container",)
        if self.spec["mother"] is PickPlaceSinkToCounter:
            return ("container",)
        return ()

    def goal_point(self):
        return region_point(self, getattr(self, self._goal), self._goal)

    def _placement_matches(self, name, kind):
        mother = self.spec["mother"]
        if mother is PickPlaceSinkToCounter:
            return any(sink_to_counter_placement(self, name, c) for c in self.goal_containers())
        if mother is PickPlaceDrawerToCounter:
            return OU.check_obj_any_counter_contact(self, name)
        if mother is PickPlaceCounterToStove:
            pan = "sink_pan" if kind == "sink" else "container"
            return OU.check_obj_in_receptacle(self, name, pan, th=0.07)
        if kind == "coffee":
            return self.coffee.check_receptacle_placement_for_pouring(self, name)
        return OU.obj_inside_of(self, name, getattr(self, kind))

    def _in_goal(self, name, kind):
        return self._placement_matches(name, kind) and OU.gripper_obj_far(self, name)

    def _check_success(self):
        if not self._ready or not self._in_goal(self.target_name, self._goal):
            return False
        if self._goal == "region":
            return self._region_matches()
        if self.split == "spatial":
            return not any(
                self._placement_matches(name, self._goal)
                for name in self.objects
                if name.startswith("item") and name != self.target_name
            )
        if self.split == "rebind":
            other = next(k for k in self.spec["goals"] if k != self._goal)
            return not self._in_goal(self.target_name, other)
        if self.spec["change"] == "sideways":
            return self._handle_grasp
        return not self._barrier_hit

    def _load_model(self, **kwargs):
        super()._load_model(**kwargs)
        if any(
            g.get("name") in ("xsteer_platform", "xsteer_barrier")
            for g in self.model.worldbody.iter("geom")
        ):
            return
        if self.split != "motion" or self.spec["change"] == "sideways":
            return
        pos, quat, obj = self.object_placements["obj"]
        pos = np.array(pos)
        change = self.spec["change"]
        if change == "raised":
            center = pos.copy()
            center[2] += obj.bottom_offset[2] - 0.04 - 0.01
            size = [0.11, 0.11, 0.04]
            yaw = self.counter.rot
        else:
            center, size, yaw = self._barrier_geometry(pos, obj)
        self._barrier_name = "xsteer_platform" if change == "raised" else "xsteer_barrier"
        parent = self.model.worldbody
        orientation = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        geom_pose = {"pos": center, "quat": orientation}
        if change == "rail":
            # Drawer placement is shifted once the opened drawer has a compiled pose.
            # A mocap body keeps the contact broad phase correct after that shift.
            parent = new_body("xsteer_rail", pos=center, quat=orientation, mocap="true")
            self.model.worldbody.append(parent)
            geom_pose = {}
        parent.append(
            new_geom(
                name=self._barrier_name,
                type="box",
                size=size,
                rgba=[0.55, 0.25, 0.08, 1],
                group=1,
                **geom_pose,
            )
        )
        self._obstacle_center = center.copy()
        self._obstacle_half = np.array(size)

    def _barrier_geometry(self, start, obj):
        goal = self.goal_point()
        travel = goal - start
        yaw = np.arctan2(travel[1], travel[0])
        if self.spec["change"] == "rail":
            center = start + 0.4 * travel
            half_height = 0.065
            center[2] = start[2] + obj.top_offset[2] + 0.006 + half_height
            return center, [0.025, 0.18, half_height], yaw
        center = start + 0.5 * travel
        if self._goal == "stove":
            # Plant the barrier at the source surface, across the route to the cooktop.
            center[2] = start[2] + obj.bottom_offset[2] + 0.10
            return center, [0.025, 0.14, 0.10], yaw
        return center, [0.025, 0.06, 0.08], yaw

    def _update_sliding_fxtr_obj_placement(self):
        super()._update_sliding_fxtr_obj_placement()
        if self.split == "motion" and self.spec["change"] == "rail":
            # Drawer opening translates its contents after model construction.
            pos = np.array(self.object_placements["obj"][0])
            self._obstacle_center, _, yaw = self._barrier_geometry(pos, self.objects["obj"])
            self.sim.data.set_mocap_pos("xsteer_rail", self._obstacle_center)
            self.sim.data.set_mocap_quat("xsteer_rail", [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])

    def handle_geoms(self):
        model = self.sim.model
        obj = self.objects["obj"]
        names = []
        for name in obj.contact_geoms:
            mesh_id = model.geom_dataid[model.geom_name2id(name)]
            if mesh_id < 0:
                continue
            mesh_name = model.mesh_id2name(mesh_id).removeprefix(obj.naming_prefix)
            if mesh_name in HANDLE_MESHES:
                names.append(name)
        return names

    def grasped_handle(self):
        return bool(
            self._handle_geoms
            and self._check_grasp(self.robots[0].gripper["right"], self._handle_geoms)
        )

    def _motion_collision_geoms(self):
        robot = self.robots[0]
        models = [self.objects["obj"], robot.robot_model, robot.robot_model.base]
        models.extend(robot.gripper.values())
        return set().union(*(geoms(self, model) for model in models))

    def _observe_motion(self):
        if not self._ready or self.split != "motion":
            return
        change = self.spec["change"]
        if change == "sideways":
            self._handle_grasp = self._handle_grasp or self.grasped_handle()
        if change in ("rail", "detour"):
            gid = self.sim.model.geom_name2id(self._barrier_name)
            for c in self.sim.data.contact[: self.sim.data.ncon]:
                if (c.geom1 == gid and c.geom2 in self._collision_geoms) or (
                    c.geom2 == gid and c.geom1 in self._collision_geoms
                ):
                    self._barrier_hit = True

    def _pre_action(self, action, policy_step=False):
        # Read contacts after step1 at every physics substep, not just control frames.
        self._observe_motion()
        return super()._pre_action(action, policy_step)

    def _post_action(self, action):
        self._observe_motion()
        return super()._post_action(action)

    def task_diagnostics(self):
        return dict(
            terminal=self._check_success(),
            barrier_collision=self._barrier_hit,
            handle_grasp_verified=self._handle_grasp,
            selected_object=self.target_name,
        )


REGISTERED = {}
for split, specs in [("spatial", SPATIAL), ("rebind", REBIND), ("motion", MOTION)]:
    for name, spec in specs.items():
        row = PROPOSALS[name]
        if split == "spatial":
            factor_check = (
                "exclusive landmark-relative region"
                if spec["goal"] == "region"
                else "exclusive named instance"
            )
        elif split == "rebind":
            factor_check = "selected destination binding, exclusive where goals overlap"
        else:
            factor_check = {
                "raised": "raised initial pose",
                "sideways": "latched handle grasp",
                "detour": "latched collision avoidance",
                "rail": "latched collision avoidance",
            }[spec["change"]]
        cls = type(
            name,
            (ProposalPlacement, spec["mother"]),
            dict(
                spec=spec,
                split=split,
                __module__=__name__,
                __doc__=(
                    f"Mother task: {spec['mother'].__name__}.\n"
                    f"Change: {row['scene']}\n"
                    f"Success: native {spec['mother'].__name__} success + {factor_check}."
                ),
            ),
        )
        globals()[name] = cls
        REGISTERED[name] = cls
SOLVERS = dict.fromkeys(REGISTERED, solve_placement)
