"""Native task segments share one continuous world, with independent event evidence."""

import importlib
import json
from types import SimpleNamespace

import numpy as np
from envs._base_task import Base_Task
from envs.utils import ArmTag

from .checkers import Evidence
from .composition_catalog import ACTORS, COMPOSITIONS, ORDERS
from .composition_oracles import checked_grasp, drawer_oracle, switch_oracle
from .composition_sequence import HandoverMonitor, monitors
from .geometry import bounds
from .motion import MotionMixin
from .motion_drawer import MotionDrawer
from .motion_evidence import entity_ids


class Component:
    """Keep mother-specific attributes separate while sharing the scene and robot."""

    def __getattr__(self, name):
        return getattr(self.world, name)

    def __setattr__(self, name, value):
        if (
            name in ("plan_success", "need_plan", "take_action_cnt", "eval_success")
            and "world" in self.__dict__
        ):
            setattr(self.world, name, value)
        else:
            object.__setattr__(self, name, value)

    def move(self, *actions, **kwargs):
        return self.world.move(*actions, **kwargs)

    def grasp_actor(
        self, actor, arm_tag, pre_grasp_dis=0.1, grasp_dis=0.0, contact_point_id=None, **kwargs
    ):
        if self.native_name == "handover_block" and actor is self.box:
            return self.checked_grasp(
                actor,
                arm_tag,
                pre_dis=pre_grasp_dis,
                grasp_dis=grasp_dis,
                contact_ids=contact_point_id,
            )
        return super().grasp_actor(
            actor,
            arm_tag=arm_tag,
            pre_grasp_dis=pre_grasp_dis,
            grasp_dis=grasp_dis,
            contact_point_id=contact_point_id,
            **kwargs,
        )

    checked_grasp = checked_grasp
    move_subject = MotionMixin.move_subject

    def place_actor(self, actor, *args, **kwargs):
        if (
            self.native_name == "handover_block"
            and actor is self.box
            and kwargs.get("is_open", True)
        ):
            # Some legal receiver grips put the palm at tabletop height on the
            # exact placement pose. Release 35 mm above the platform and allow
            # gravity to settle the block; the physical checker still requires
            # actual platform support and a stable released block.
            kwargs.update(pre_dis=0.06, dis=0.035)
        return super().place_actor(actor, *args, **kwargs)


def native_component(world, name):
    mother = getattr(importlib.import_module("envs." + name), name)
    cls = type("Native_" + name, (Component, mother), {})
    instance = cls()
    instance.world = world
    instance.mother = mother
    instance.native_name = name
    instance.stage_success_tag = False
    instance.info = {"info": {}}
    return instance


def actor_bounds(actor):
    if hasattr(actor.actor, "get_links"):
        rows = [
            bounds(SimpleNamespace(actor=link.entity, config={}))
            for link in actor.actor.get_links()
            if link.collision_shapes
        ]
        return np.min([r[0] for r in rows], axis=0), np.max([r[1] for r in rows], axis=0)
    return bounds(actor)


class CompositionEvidence(Evidence):
    def __init__(self, env):
        super().__init__(env)
        self.monitors = monitors()
        self.touched = set()
        self.grasped = [set() for _ in env.components]
        self.native_latches = [False] * 3
        self.valid = [False] * 3
        self.stable = [0] * 3
        self.previous = [c.subject.get_pose().p.copy() for c in env.components]
        self.raw_native = [False] * 3
        self.currently_held = [set() for _ in env.components]
        self.handover = HandoverMonitor()

    def sample(self):
        super().sample()
        env = self.env
        contacts = env.scene.get_contacts()
        starts, finishes = set(), set()
        all_fingers = set().union(*(g for groups in self.fingers.values() for g in groups))
        for i, c in enumerate(env.components):
            ids = c.subject_ids
            fingers, supporting, on_table = set(), False, False
            for contact in contacts:
                bodies = {b.entity.per_scene_id for b in contact.bodies}
                active = [p for p in contact.points if np.linalg.norm(p.impulse) > 1e-7]
                if not active or not bodies & ids:
                    continue
                fingers.update(bodies & all_fingers)
                if bodies & c.support_ids and any(abs(p.normal[2]) > 0.3 for p in active):
                    supporting = True
                if env.table.per_scene_id in bodies and any(abs(p.normal[2]) > 0.3 for p in active):
                    on_table = True
            held_by = {
                arm for arm, groups in self.fingers.items() if all(g & fingers for g in groups)
            }
            self.grasped[i].update(held_by)
            self.currently_held[i] = held_by
            if c.native_name == "handover_block":
                previous = self.handover.complete
                self.handover.observe(held_by, supporting or on_table)
                if self.handover.complete and not previous:
                    self.events.append(
                        dict(event="left_to_right_transfer", stage=i, step=self.steps)
                    )
            if c.native_name == "put_object_cabinet":
                # Drawer manipulation begins the segment, even before the payload is grasped.
                for contact in contacts:
                    bodies = {b.entity.per_scene_id for b in contact.bodies}
                    if (
                        bodies & c.support_ids
                        and bodies & all_fingers
                        and any(np.linalg.norm(p.impulse) > 1e-7 for p in contact.points)
                    ):
                        fingers.update(bodies & all_fingers)
            if fingers:
                starts.add(i)
                if i not in self.touched:
                    self.touched.add(i)
                    self.events.append(dict(event="segment_started", stage=i, step=self.steps))
            c.stage_success_tag = self.native_latches[i]
            native = bool(c.mother.check_success(c))
            if c.native_name != "turn_switch":
                self.native_latches[i] = c.stage_success_tag
            self.raw_native[i] = native
            if c.destination is None:
                if c.native_name == "turn_switch":
                    # The native skill is a switch press, not a promise to keep
                    # holding the joint while doing later stages.
                    self.stable[i] = self.stable[i] + 1 if native and fingers else 0
                    if self.stable[i] >= 25 and not self.native_latches[i]:
                        self.native_latches[i] = True
                        self.events.append(
                            dict(
                                event="switch_activated",
                                stage=i,
                                step=self.steps,
                                qpos=c.subject.get_qpos().tolist(),
                            )
                        )
                    valid = self.native_latches[i]
                else:
                    valid = native and (i in self.touched or i in starts)
            else:
                pose = c.subject.get_pose().p
                still = np.linalg.norm(pose - self.previous[i]) < 0.0005
                self.previous[i] = pose.copy()
                physical = supporting and not fingers and bool(self.grasped[i])
                if c.native_name == "put_object_cabinet":
                    physical = physical and MotionDrawer.target_region(c)
                if c.native_name == "handover_block":
                    physical = physical and self.handover.complete
                self.stable[i] = self.stable[i] + 1 if native and physical and still else 0
                valid = self.stable[i] >= 125
            self.valid[i] = bool(valid)
            if valid:
                finishes.add(i)
        for condition, monitor in self.monitors.items():
            before = monitor.cursor
            monitor.observe(starts, finishes, self.steps)
            if monitor.cursor != before:
                self.events.append(
                    dict(
                        event="segment_completed",
                        condition=condition,
                        stage=monitor.order[before],
                        step=self.steps,
                    )
                )

    def result(self, condition=None):
        monitor = self.monitors[condition or self.env.condition]
        rubric = {"order": monitor.violation is None, "sequence_complete": monitor.success}
        rubric.update(
            {
                f"stage_{i}_complete": any(e["stage"] == i for e in monitor.completed)
                for i in range(3)
            }
        )
        rubric.update({f"stage_{i}_goal": self.valid[i] for i in range(3)})
        return {"success": all(rubric.values()), "rubric": rubric}


class CompositionTask(Base_Task):
    conditions = ("A", "B")
    composition_name = ""

    def setup_demo(self, **kwargs):
        self.condition = kwargs.pop("condition", "A")
        if self.condition not in ORDERS:
            raise ValueError(self.condition)
        self.scene_seed = kwargs.get("seed", 0)
        self._init_task_env_(**kwargs)
        self.evidence = CompositionEvidence(self)
        original = self.scene.step

        def step():
            original()
            self.evidence.sample()

        self.scene.step = step

    def load_actors(self):
        spec = next(s for s in COMPOSITIONS if s[1] == self.composition_name)
        self.components, self.objects = [], {}
        occupied = []
        for i, name in enumerate(spec[2]):
            for _attempt in range(300):
                component = native_component(self, name)
                before = set(self.scene.entities)
                component.mother.load_actors(component)
                self.position_component(component)
                actors = {
                    k: v
                    for k, v in vars(component).items()
                    if hasattr(v, "actor") and hasattr(v, "get_pose")
                }
                boxes = [actor_bounds(a) for a in actors.values()]
                collision = any(
                    np.all(a[0][:2] < b[1][:2] + 0.005) and np.all(b[0][:2] < a[1][:2] + 0.005)
                    for a in boxes
                    for b in occupied
                )
                allowed = not collision
                if name == "turn_switch":
                    allowed &= component.model_id == 0
                if name == "place_empty_cup":
                    allowed &= (
                        component.cup.get_pose().p[0] < 0
                        and component.coaster.get_pose().p[0] < -0.06
                    )
                if name == "place_phone_stand":
                    allowed &= component.phone_id == 1 and component.stand_id == 1
                if name == "place_container_plate":
                    allowed &= component.actor_name == "002_bowl"
                    if self.composition_name == "tableware":
                        allowed &= (
                            component.container.get_pose().p[0] > 0
                            and component.plate.get_pose().p[0] > 0.06
                        )
                if name == "put_object_cabinet":
                    allowed &= (
                        component.selected_modelname == "073_rubikscube"
                        and component.selected_model_id == 0
                    )
                if allowed:
                    break
                for entity in set(self.scene.entities) - before:
                    self.scene.remove_entity(entity)
            else:
                raise RuntimeError(f"Cannot place native component {name} without overlap")
            subject, target = ACTORS[name]
            component.subject = getattr(component, subject)
            component.destination = getattr(component, target) if target else None
            component.subject_ids = entity_ids(component.subject)
            component.support_ids = entity_ids(component.destination) if target else set()
            if name == "put_object_cabinet":
                component.variant = "left" if component.subject.get_pose().p[0] < 0 else "right"
                component.support_ids = {component.cabinet.link_dict["link_1"].entity.per_scene_id}
            self.components.append(component)
            self.objects.update({f"segment_{i}_{key}": value for key, value in actors.items()})
            occupied.extend(boxes)

    def position_component(self, component):
        # Allocate native fixture groups in the shared reachable tabletop workspace.
        # Allocation is identical for A and B and independent of action outcomes.
        name = component.native_name
        positions = {}
        if self.composition_name == "tableware":
            positions = {
                "place_empty_cup": {"cup": (-0.27, -0.05), "coaster": (-0.09, -0.18)},
                "turn_switch": {"switch": (-0.025, 0.10)},
                "place_container_plate": {"container": (0.26, -0.08), "plate": (0.075, -0.145)},
            }.get(name, {})
        elif self.composition_name == "drawer":
            positions = {
                "put_object_cabinet": {"cabinet": (0.045, 0.155), "object": (0.25, -0.195)},
                "turn_switch": {"switch": (0.23, 0.10)},
                "place_container_plate": {"container": (-0.27, 0.03), "plate": (-0.20, -0.17)},
            }.get(name, {})
        for attr, xy in positions.items():
            actor = getattr(component, attr)
            pose = actor.get_pose()
            pose.p = [*xy, pose.p[2]]
            if name == "put_object_cabinet" and attr == "object":
                pose.q = [0.70710678, 0.70710678, 0, 0]
            if name == "turn_switch":
                # 135 degrees, rounded to a float32 unit quaternion. The nearest
                # independently rounded sin/cos pair oscillates by one ULP when
                # PhysX normalizes it during snapshot restore.
                pose.q = [0.38268343, 0, 0, 0.92387956]
            if hasattr(actor.actor, "set_root_pose"):
                actor.actor.set_root_pose(pose)
            else:
                actor.actor.set_pose(pose)
        if name == "put_object_cabinet":
            component.arm_tag = ArmTag("right" if component.object.get_pose().p[0] > 0 else "left")

    def configure_oracle(self):
        for arm in ("left", "right"):
            getattr(self.robot, arm + "_planner").motion_fallback = True

    def check_success(self):
        return hasattr(self, "evidence") and self.evidence.result()["success"]

    def move(self, *actions, **kwargs):
        result = super().move(*actions, **kwargs)
        if hasattr(self, "evidence") and not self.plan_success:
            raise RuntimeError(
                "Composition native primitive planning failed: "
                + str([str(action) for _arm, sequence in actions for action in sequence])
            )
        return result

    def play_once(self, order=None, only_stage=None):
        sequence = (only_stage,) if only_stage is not None else (order or ORDERS[self.condition])
        for i in sequence:
            c = self.components[i]
            print(
                json.dumps(dict(event="composition_oracle_start", stage=i, mother=c.native_name)),
                flush=True,
            )
            if c.native_name == "place_phone_stand":
                # Lift before translating between co-located task fixtures, then use
                # the native functional frames and alignment for ordinary placement.
                arm = ArmTag("left" if c.phone.get_pose().p[0] < 0 else "right")
                self.move(self.grasp_actor(c.phone, arm_tag=arm, pre_grasp_dis=0.08))
                self.move(self.move_by_displacement(arm, z=0.12))
                wrist = np.asarray(
                    self.get_place_pose(
                        c.phone,
                        arm,
                        c.stand.get_functional_point(0),
                        functional_point_id=0,
                        constrain="align",
                        pre_dis=0.0,
                    )
                )
                above = wrist.copy()
                above[2] += 0.14
                self.move(self.move_to_pose(arm, above))
                self.move(self.move_to_pose(arm, wrist))
                self.move(self.open_gripper(arm))
            elif c.native_name == "put_object_cabinet":
                drawer_oracle(c)
            elif c.native_name == "turn_switch":
                switch_oracle(c)
            elif c.native_name == "place_container_plate":
                arm = ArmTag("left" if c.container.get_pose().p[0] < 0 else "right")
                self.move(
                    self.grasp_actor(
                        c.container,
                        arm_tag=arm,
                        contact_point_id=[0, 2][int(arm == "left")],
                        pre_grasp_dis=0.1,
                    )
                )
                self.move(self.move_by_displacement(arm, z=0.12))
                point = c.subject.get_pose().p.copy()
                point[:2] = c.plate.get_pose().p[:2]
                c.move_subject(arm, point)
                drop = bounds(c.plate)[1][2] + 0.015 - bounds(c.container)[0][2]
                self.move(self.move_by_displacement(arm, z=float(drop)))
                self.move(self.open_gripper(arm, pos=0.5))
                self.move(self.move_by_displacement(arm, z=0.08, move_axis="arm"))
                self.move(self.move_by_displacement(arm, z=0.08))
                self.move(self.open_gripper(arm))
            else:
                c.mother.play_once(c)
            for arm in (ArmTag("left"), ArmTag("right")):
                self.move(self.open_gripper(arm))
                pose = np.asarray(self.get_arm_pose(arm))
                home = np.asarray(getattr(self.robot, str(arm) + "_original_pose"))
                if np.linalg.norm(pose[:3] - home[:3]) > 0.02:
                    if c.native_name in ("handover_block", "put_object_cabinet"):
                        self.move(self.move_by_displacement(arm, z=0.08, move_axis="arm"))
                    elif pose[2] < 1.0:
                        self.move(self.move_by_displacement(arm, z=0.10))
                    self.move(self.back_to_origin(arm))
            for _ in range(250):
                self.scene.step()
            self.evidence.events.append(
                dict(
                    event="oracle_segment_end",
                    stage=i,
                    step=self.evidence.steps,
                    native=self.evidence.raw_native[i],
                    valid=self.evidence.valid[i],
                )
            )
            print(json.dumps(self.evidence.events[-1]), flush=True)
        return self.info


TASK_CLASSES = {
    "Composition_" + name: type(
        "Composition_" + name, (CompositionTask,), {"composition_name": name}
    )
    for _, name, _, _ in COMPOSITIONS
}
