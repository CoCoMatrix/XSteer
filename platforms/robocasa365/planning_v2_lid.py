"""PackFruitContainer derivative with a lift-off or captured, sliding cover."""

import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from robocasa.environments.kitchen.composite.packing_lunches.pack_fruit_container import (
    PackFruitContainer,
)
from robocasa.environments.kitchen.kitchen import Kitchen
from robocasa.models import assets_root
from robocasa.models.fixtures.counter import Counter
from robocasa.utils.env_utils import set_robot_to_position
from scipy.spatial.transform import Rotation

from .policy_io import RoboCasa365PolicyIO
from .tasks.ep_physics import contacts, released_and_still, supported_by

INSTRUCTION = "Open the container and place its lid on the counter."
SOURCE = Path(assets_root) / "objects/lightwheel/tupperware/Tupperware032"


def box(body, name, center, half, mass, friction="0.35 0.003 0.0001"):
    def fmt(v):
        return " ".join(str(float(i)) for i in v)

    ET.SubElement(
        body,
        "geom",
        name=name,
        type="box",
        pos=fmt(center),
        size=fmt(half),
        mass=str(mass),
        friction=friction,
        group="1",
        rgba="0.12 0.43 0.47 1",
        solref="0.005 1",
    )


class DevPlanningLid(PackFruitContainer):
    def __init__(self, *args, planning_condition="A", layout_seed=0, **kwargs):
        if planning_condition not in ("A", "B"):
            raise ValueError(planning_condition)
        self.planning_condition = planning_condition
        self.condition = planning_condition
        self.layout_seed = int(layout_seed)
        super().__init__(*args, **kwargs)

    def _setup_kitchen_references(self):
        Kitchen._setup_kitchen_references(self)
        self.counter = self.register_fixture_ref("counter", dict(id="island_island_group_1"))
        self.init_robot_base_ref = self.counter
        self.worktop_prefixes = tuple(
            f"{fx.name}_top" for fx in self.fixtures.values() if isinstance(fx, Counter)
        )

    def _setup_scene(self):
        Kitchen._setup_scene(self)

    def get_ep_meta(self):
        meta = Kitchen.get_ep_meta(self)
        meta["lang"] = INSTRUCTION
        return meta

    def _get_obj_cfgs(self):
        return [
            dict(
                name=name,
                obj_groups=str(path / "model.xml"),
                placement=dict(fixture=self.counter, size=(0.8, 0.36), pos=(0, -1), rotation=0),
            )
            for name, path in (("tupperware", SOURCE), ("lid", SOURCE / "Tupperware032_Lid"))
        ]

    def sample_object(self, groups, **kwargs):
        # The nested, manufacturer-matched lid lives outside the top-level
        # object registry. Load its original MJCF through native MJCFObject.
        if groups in (str(SOURCE / "model.xml"), str(SOURCE / "Tupperware032_Lid/model.xml")):
            cat = "lid" if "_Lid/" in groups else "tupperware"
            return dict(mjcf_path=groups, scale=1.0), dict(
                groups_containing_sampled_obj=[cat],
                cat=cat,
                groups=cat,
                split=None,
                mjcf_path=groups,
            )
        return super().sample_object(groups, **kwargs)

    def edit_model_xml(self, xml):
        root = ET.fromstring(super().edit_model_xml(xml))
        tub = root.find(".//body[@name='tupperware_main']")
        lid = root.find(".//body[@name='lid_main']")
        if tub.find("geom[@name='tupperware_foot']") is None:
            box(
                tub,
                "tupperware_foot",
                (0, 0, -0.033),
                (0.077, 0.048, 0.003),
                0.40,
                "1.5 .005 .0001",
            )
            for sign in (-1, 1):
                y = sign * 0.059
                box(tub, f"tupperware_sill{sign}", (0, y, 0.035), (0.092, 0.005, 0.003), 0.012)
                box(
                    tub,
                    f"tupperware_side{sign}",
                    (0, sign * 0.0655, 0.044),
                    (0.092, 0.002, 0.010),
                    0.010,
                )
                if self.planning_condition == "B":
                    box(
                        tub, f"tupperware_flange{sign}", (0, y, 0.057), (0.092, 0.008, 0.002), 0.008
                    )
            box(lid, "lid_pull", (0, 0, 0.024), (0.023, 0.009, 0.019), 0.025, "1.4 .005 .0001")
        return ET.tostring(root, encoding="unicode")

    def _reset_internal(self):
        super()._reset_internal()
        data = self.sim.data
        frame = RoboCasa365PolicyIO(SimpleNamespace(env=self)).frames()
        pos = data.body_xpos[self.obj_body_id["tupperware"]].copy()
        rng = np.random.default_rng([self.layout_seed, 932])
        # The central bay contains a sink. Use the clear east worktop
        # and place the base opposite that bay with a small seeded offset.
        stance = np.asarray(self.init_robot_base_pos).copy()
        stance[:2] += [
            4.32 - frame.base_pos[0] + rng.uniform(-0.05, 0.05),
            -1.87 - frame.base_pos[1] + rng.uniform(-0.025, 0.025),
        ]
        set_robot_to_position(self, stance)
        self.sim.forward()
        pos[:] = [
            4.27 + rng.uniform(-0.035, 0.035),
            -2.46 + rng.uniform(-0.025, 0.025),
            self.object_placements["tupperware"][0][2],
        ]
        rot = Rotation.from_euler("z", rng.uniform(-0.07, 0.07))
        quat = rot.as_quat()[[3, 0, 1, 2]]
        for name, offset in (("tupperware", 0.004), ("lid", 0.050)):
            joint = self.objects[name].joints[0]
            data.set_joint_qpos(joint, np.r_[pos + [0, 0, offset], quat])
            data.set_joint_qvel(joint, np.zeros(6))
        self.sim.forward()
        for _ in range(100):
            self.sim.step()
        self.sim.forward()

    def lid_metrics(self):
        model, data = self.sim.model, self.sim.data
        tub, lid = [self.obj_body_id[n] for n in ("tupperware", "lid")]
        tmat, lmat = [data.body_xmat[b].reshape(3, 3) for b in (tub, lid)]
        # Separating-axis test between projected lid and the opening of the box.
        delta = (data.body_xpos[lid] - data.body_xpos[tub])[:2]
        ta, la = tmat[:2, :2], lmat[:2, :]
        axes = [np.array([-v[1], v[0]]) for v in [*ta.T, *la.T] if np.linalg.norm(v) > 1e-5]
        clear = any(
            abs(ax @ delta) > abs(ax @ ta) @ [0.084, 0.054] + abs(ax @ la) @ [0.093, 0.064, 0.009]
            for ax in axes
        )
        separated = not any(
            model.body_rootid[model.geom_bodyid[g]] == tub for g, _, _ in contacts(self, "lid")
        )
        return dict(
            opening_exposed=bool(clear),
            lid_separated=separated,
            box_upright=bool(tmat[2, 2] > 0.93),
            lid_on_counter=bool(supported_by(self, "lid", self.worktop_prefixes)),
            box_on_counter=bool(supported_by(self, "tupperware", self.worktop_prefixes)),
            released_settled=all(released_and_still(self, n) for n in ("lid", "tupperware")),
        )

    def _check_success(self):
        return all(self.lid_metrics().values())


def reference(ref, strategy):
    """Fixed lift/place or slide/lift/place. Never switch based on the condition."""
    env = ref.e
    io = RoboCasa365PolicyIO(SimpleNamespace(env=env))
    body = env.obj_body_id["lid"]
    origin = env.sim.data.body_xpos[body].copy()
    rot = env.sim.data.body_xmat[body].reshape(3, 3).copy()
    goal_rot = rot @ np.diag([1.0, -1.0, -1.0])

    def move(offset, grip, steps):
        goal = origin + rot @ offset
        for _ in range(steps):
            frame = io.frames()
            cmd = np.zeros(env.action_dim)
            cmd[:3] = np.clip(30 * frame.controller_rot.T @ (goal - frame.eef_pos), -1, 1)
            error = Rotation.from_matrix(goal_rot @ frame.eef_rot.T).as_rotvec()
            cmd[3:6] = np.clip(4 * frame.controller_rot.T @ error, -1, 1)
            cmd[6], cmd[-1] = grip, -1
            ref.step(cmd)

    move([0, 0, 0.14], -1, 45)
    move([0, 0, 0.026], -1, 30)
    move([0, 0, 0.026], 1, 18)
    slide = strategy in ("B", "slide")
    if slide:
        for x in np.linspace(0.015, 0.205, 14):
            move([x, 0, 0.026], 1, 4)
    move([0.205 if slide else 0, 0, 0.135], 1, 32)
    move([0.23, 0, 0.135], 1, 35)
    move([0.23, 0, -0.038], 1, 38)
    move([0.23, 0, -0.038], -1, 15)
    move([0.23, 0, 0.11], -1, 40)
