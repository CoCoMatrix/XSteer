"""Development-only physical conditions for the two-episode execution suite."""

import gzip
import json
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from robocasa import DeliverStraw, PanTransfer, StirVegetables, TurnSinkSpout
from robocasa.utils import object_utils as OU
from scipy.spatial.transform import Rotation

from .ep_initial import ROOT
from .ep_plate import prepare_plate
from .tasks.adaptation import RCMugSupport
from .tasks.ep_physics import contacts, released_and_still, supported_by
from .tasks.ep_stage1 import RCPlateSlot

TAG = "dev:execution-v2"
ASSETS = ROOT.parent / "execution_v2"
LEVELS = {
    "RC-E-Pour": ("sliding_friction", (0.12, 0.45, 0.95)),
    "RC-E-Spatula": ("shaft_extension_m", (0.0, 0.025, 0.050)),
    "RC-E-Spout": ("spout_extension_m", (-0.035, 0.0, 0.035)),
    "RC-E-Straw": ("tip_extension_m", (0.020, 0.030, 0.040)),
    "RC-E3": ("support_height_m", (0.010, 0.020, 0.030)),
    "RC-E-Slot": ("slot_angle_deg", (-6.0, 0.0, 6.0)),
}


def conditions(entry, seed, kwargs):
    name, levels = LEVELS[entry.entry_id]
    code = list(LEVELS).index(entry.entry_id) + 1
    rng = np.random.default_rng([seed, code, 7261])
    level = kwargs.pop("execution_level", int(rng.integers(len(levels))))
    if type(level) is not int or not 0 <= level < len(levels):
        raise ValueError(f"Invalid execution level {level} for {entry.entry_id}")
    layout = kwargs.pop("layout_seed", seed)
    settings = dict(parameter=name, value=levels[level], level=level, layout_seed=layout)
    if entry.entry_id == "RC-E-Straw":
        settings["insertion_only"] = kwargs.pop("insertion_only", False)
    if entry.entry_id == "RC-E-Pour" and kwargs.pop("shallow_pan", False):
        settings["shallow_pan"] = True
    return settings


def vec(element, key):
    return np.fromstring(element.get(key), sep=" ")


def fmt(v):
    return " ".join(f"{n:.10g}" for n in v)


def collision_geoms(root, name):
    return [
        g
        for g in root.find(f".//body[@name='{name}_main']").iter("geom")
        if g.get("contype", "1") != "0" and g.get("group", "0") == "0"
    ]


def local_position(env, name, origin, rotation):
    return rotation.T @ (env.sim.data.body_xpos[env.obj_body_id[name]] - origin)


def ring(body, prefix, radius, outer, height, bottom, rgba):
    # Tangential boxes meet at the corners, leaving an open polygonal bore.
    for i in range(24):
        angle = i * 2 * np.pi / 24
        mid = (radius + outer) / 2
        ET.SubElement(
            body,
            "geom",
            name=f"{prefix}_{i}",
            type="box",
            pos=fmt([mid * np.cos(angle), mid * np.sin(angle), bottom + height / 2]),
            quat=fmt([np.cos(angle / 2), 0, 0, np.sin(angle / 2)]),
            size=fmt([(outer - radius) / 2, outer * np.tan(np.pi / 24), height / 2]),
            rgba=rgba,
            density="450",
            group="1",
        )


def shallow_pan(env, root):
    model = env.sim.model
    body = root.find(".//body[@name='vegetable_container_main']")
    # The asset's inertial mass is on its welded mesh child rather than the
    # free-joint root. Pin that child's original compiled local inertia.
    child = next(b for b in body.iter("body") if b.find("geom[@mesh]") is not None)
    geom = child.find("geom[@mesh]")
    idx = model.geom_bodyid[model.geom_name2id(geom.get("name"))]
    if model.body_mass[idx] <= 0:
        raise ValueError("No native pan inertia on the collision body")
    ET.SubElement(
        child,
        "inertial",
        pos=fmt(model.body_ipos[idx]),
        quat=fmt(model.body_iquat[idx]),
        mass=str(model.body_mass[idx]),
        diaginertia=fmt(model.body_inertia[idx]),
    )
    for mesh in root.findall("./asset/mesh"):
        if not mesh.get("name", "").startswith("vegetable_container_"):
            continue
        path = Path(mesh.get("file"))
        if "pan_6" not in path.parts:
            raise ValueError(path)
        scale = vec(mesh, "scale")

        def lower(vertex, scale=scale):
            x, y, z = vertex * scale
            # The bowl center is at OBJ y=-90 mm; retain the grip beyond its neck.
            weight = np.clip((0.055 - y) / 0.035, 0, 1)
            return np.array([x, y, z - 0.8 * weight * max(0.0, z + 0.022)]) / scale

        mesh.set("file", str(deform_obj(env, path, lower)))


class DevPour(PanTransfer):
    def edit_fixture(self, root, value):
        pairs = root.find("contact")
        if pairs is None:
            pairs = ET.SubElement(root, "contact")
        for pan in collision_geoms(root, "vegetable_container"):
            for food in collision_geoms(root, "vegetable"):
                ET.SubElement(
                    pairs,
                    "pair",
                    geom1=pan.get("name"),
                    geom2=food.get("name"),
                    condim="4",
                    friction=fmt([value, value, 0.003, 0.0001, 0.0001]),
                )

    def _check_success(self):
        return bool(
            super()._check_success()
            and released_and_still(self, "vegetable")
            and supported_by(self, "vegetable", "plate_")
            and released_and_still(self, "vegetable_container")
            and getattr(self, "pan_was_lifted", False)
        )

    def update_state(self):
        super().update_state()
        if getattr(self, "dev_ready", False):
            pan = "vegetable_container"
            if (
                OU.check_obj_grasped(self, pan)
                and self.sim.data.body_xpos[self.obj_body_id[pan], 2] > self.pan_z + 0.025
            ):
                self.pan_was_lifted = True


class DevSpatula(StirVegetables):
    def edit_fixture(self, root, value):
        # The calibrated spatula_13 OBJ longitudinal axis is +X towards the blade.
        # Stretch only the straight neck, preserving the handle and blade rigidly.
        for mesh in root.findall("./asset/mesh"):
            if not mesh.get("name", "").startswith("spatula_"):
                continue
            path = Path(mesh.get("file"))
            if "spatula_13" not in path.parts:
                raise ValueError(f"Unsupported spatula mesh {path.name}")
            scale_x = vec(mesh, "scale")[0]
            path = deform_obj(
                self,
                path,
                lambda p, scale_x=scale_x: (
                    p + np.array([value / scale_x * np.clip((p[0] + 0.10) / 0.30, 0, 1), 0, 0])
                ),
            )
            mesh.set("file", str(path))
        pot = root.find(".//body[@name='pot_main']")
        ET.SubElement(
            pot,
            "site",
            type="cylinder",
            name="exec_food_goal",
            pos=fmt([self.target_offset, -0.034, 0.008]),
            size=".023 .001",
            rgba="0.15 0.8 0.3 0.8",
            group="1",
        )
        ET.SubElement(
            pot,
            "geom",
            type="cylinder",
            name="exec_goal_marker",
            pos=fmt([self.target_offset, -0.034, 0.008]),
            size=".023 .0005",
            group="1",
            mass="0",
            contype="0",
            conaffinity="0",
            rgba=".15 .8 .3 .85",
        )

    def update_state(self):
        super().update_state()
        if not getattr(self, "dev_ready", False):
            return
        pos = self.sim.data.body_xpos[self.obj_body_id["veg1"]].copy()
        if self.check_contact(self.robots[0].gripper["right"], self.objects["veg1"]):
            self.food_touched = True
        if self.check_contact(
            self.objects["spatula"], self.objects["veg1"]
        ) and OU.check_obj_grasped(self, "spatula"):
            if np.linalg.norm(pos - self.prev_food) > 0.0003:
                self.food_pushed = True
        self.prev_food = pos

    def _check_success(self):
        if not getattr(self, "dev_ready", False):
            return False
        p = self.sim.data.get_site_xpos("exec_food_goal")
        rot = self.sim.data.body_xmat[self.obj_body_id["pot"]].reshape(3, 3)
        delta = local_position(self, "veg1", p, rot)
        return bool(
            self.food_pushed
            and not self.food_touched
            and np.linalg.norm(delta[:2]) < 0.023
            and OU.check_obj_in_receptacle(self, "veg1", "pot")
            and released_and_still(self, "veg1")
        )


def deform_obj(env, src, transform):
    # All source assets stay immutable. MuJoCo retains the original texture/UV mapping.
    import tempfile

    if not hasattr(env, "mesh_dir"):
        env.mesh_dir = tempfile.TemporaryDirectory(prefix="rc-execution-mesh-")
    dest = Path(env.mesh_dir.name) / src.name
    with src.open() as inp, dest.open("w") as out:
        for line in inp:
            if line.startswith("v "):
                line = "v " + fmt(transform(np.fromstring(line[2:], sep=" ")[:3])) + "\n"
            out.write(line)
    return dest


class DevSpout(TurnSinkSpout):
    def edit_fixture(self, root, value):
        body = next(
            b
            for b in root.iter("body")
            if b.get("name", "").endswith("_spout") and b.find("joint") is not None
        )
        joint, water = body.find("joint"), body.find("site")
        a = vec(joint, "pos")
        b = vec(water, "pos")
        direction = b - a
        direction[2] = 0
        length = np.linalg.norm(direction)
        direction /= length
        self.spout_joint, self.outlet = joint.get("name"), water.get("name")

        def stretch(p):
            return p + direction * value * np.clip((p - a) @ direction / length, 0, 1)

        water.set("pos", fmt(stretch(b)))
        for g in body.findall("geom"):
            if g.get("mesh"):
                mesh = root.find(f"./asset/mesh[@name='{g.get('mesh')}']")
                scale = vec(mesh, "scale")
                path = deform_obj(
                    self, Path(mesh.get("file")), lambda p, scale=scale: stretch(p * scale) / scale
                )
                mesh.set("file", str(path))
            elif g.get("type") == "cylinder":
                q = (
                    Rotation.from_quat(np.roll(vec(g, "quat"), -1))
                    if g.get("quat")
                    else Rotation.identity()
                )
                center = vec(g, "pos")
                r, half = vec(g, "size")
                axis = q.as_matrix()[:, 2]
                ends = [stretch(center + s * half * axis) for s in (-1, 1)]
                for k in ("pos", "quat"):
                    g.attrib.pop(k, None)
                g.set("fromto", fmt(np.concatenate(ends)))
                g.set("size", str(r))
            else:
                raise ValueError("Unsupported spout collision shape")
        # Replace the native sink distractor with a lightweight freestanding cup.
        cup = root.find(".//body[@name='distr_sink_main']")
        for g in list(cup):
            if g.tag in ("geom", "body", "inertial"):
                cup.remove(g)
        ET.SubElement(
            cup,
            "geom",
            type="cylinder",
            name="exec_cup_floor",
            group="1",
            size=".036 .003",
            pos="0 0 .003",
            rgba=".2 .65 .75 1",
            density="700",
        )
        ring(cup, "exec_cup_wall", 0.032, 0.036, 0.050, 0.006, ".2 .65 .75 1")

    def outlet_position(self):
        # The native water site is centered halfway along the vertical stream.
        idx = self.sim.model.site_name2id(self.outlet)
        return (
            self.sim.data.site_xpos[idx]
            + self.sim.data.site_xmat[idx].reshape(3, 3)[:, 2] * self.sim.model.site_size[idx, 1]
        )

    def _check_success(self):
        if not getattr(self, "dev_ready", False):
            return False
        d = self.sim.data
        idx = self.obj_body_id["distr_sink"]
        rot = d.body_xmat[idx].reshape(3, 3)
        p = d.body_xpos[idx]
        opening = p + rot @ np.array([0, 0, 0.056])
        tip = self.outlet_position()
        return bool(
            tip[2] > opening[2]
            and np.linalg.norm(tip[:2] - opening[:2]) < 0.031
            and rot[2, 2] > 0.98
            and np.linalg.norm(p - self.cup_anchor) < 0.006
            and abs(d.get_joint_qvel(self.spout_joint)) < 0.035
            and released_and_still(self, "distr_sink")
        )


class DevStraw(DeliverStraw):
    def edit_fixture(self, root, value):
        straw = root.find(".//body[@name='straw_main']")
        bounds = straw.find("geom[@name='straw_reg_bbox']")
        half = vec(bounds, "size")[1]
        # Extend the straight insertable end, leaving the opposite grip region fixed.
        # A cylinder with hemispherical tip joins the existing collision mesh.
        for end, name in [(-half - value, "exec_tip"), (half, "exec_tail")]:
            ET.SubElement(
                straw, "site", name=name, pos=fmt([0, end, 0]), size=".001", rgba="0 0 0 0"
            )
        if value:
            ET.SubElement(
                straw,
                "geom",
                name="exec_straw_extension",
                group="1",
                type="capsule",
                fromto=fmt([0, -half + 0.006, 0, 0, -half - value + 0.003, 0]),
                size=".003",
                rgba=".84 .78 .63 1",
                density="350",
            )
        cup = root.find(".//body[@name='glass_cup_main']")
        bbox = cup.find("geom[@name='glass_cup_reg_bbox']")
        self.lid_z = vec(bbox, "pos")[2] + vec(bbox, "size")[2]
        ring(cup, "exec_lid", 0.011, 0.046, 0.004, self.lid_z, ".26 .55 .63 1")
        # A molded guide under the lid prevents a released long straw from pivoting flat.
        ring(cup, "exec_lid_guide", 0.011, 0.014, 0.028, self.lid_z - 0.028, ".26 .55 .63 1")

    def _check_success(self):
        if not getattr(self, "dev_ready", False):
            return False
        d = self.sim.data
        cup = self.obj_body_id["glass_cup"]
        rot = d.body_xmat[cup].reshape(3, 3)
        ends = [rot.T @ (d.get_site_xpos(s) - d.body_xpos[cup]) for s in ("exec_tip", "exec_tail")]
        low, high = sorted(ends, key=lambda p: p[2])
        dz = high[2] - low[2]
        if dz < 0.001 or self.lid_z - low[2] < 0.022 or high[2] < self.lid_z + 0.005:
            return False
        # Test the centerline inside the molded guide as well as both lid faces.
        guide_z = max(low[2], self.lid_z - 0.028)
        guide_cross = low + (high - low) * (guide_z - low[2]) / dz
        if np.linalg.norm(guide_cross[:2]) > 0.011:
            return False
        for z in (self.lid_z, self.lid_z + 0.004):
            cross = low + (high - low) * (z - low[2]) / dz
            if np.linalg.norm(cross[:2]) + 0.003 > 0.011:
                return False
        return bool(
            rot[2, 2] > 0.97
            and low[2] > -0.052
            and released_and_still(self, "straw")
            and released_and_still(self, "glass_cup")
        )


class DevMug(RCMugSupport):
    def edit_fixture(self, root, value):
        root.find("worldbody").append(self.model.worldbody.find("body[@name='rc_support']"))


class DevSlot(RCPlateSlot):
    def edit_fixture(self, root, value):
        joint = self.dishwasher._joint_names["rack"]
        rack = next(b for b in root.iter("body") if b.find(f"joint[@name='{joint}']") is not None)
        # A removable guide in the wide central native slot. The existing rack supports the plate.
        rot = Rotation.from_euler("y", value, degrees=True)
        for side in (-1, 1):
            for i, y in enumerate((-0.176, -0.099)):
                base = np.array([side * 0.011, y, 0.029])
                tip = base + rot.apply([0, 0, 0.052])
                ET.SubElement(
                    rack,
                    "geom",
                    name=f"exec_guide_{side}_{i}",
                    group="1",
                    type="capsule",
                    fromto=fmt(np.r_[base, tip]),
                    size=".0025",
                    rgba=".83 .57 .17 1",
                    friction=".6 .005 .0001",
                    density="650",
                )
        ET.SubElement(
            rack,
            "site",
            name="exec_slot",
            pos="0 -.1375 .029",
            quat=fmt(np.roll(rot.as_quat(), 1)),
            size=".001",
            rgba="0 0 0 0",
        )

    def rack_support(self):
        model = self.sim.model
        rack = model.jnt_bodyid[model.joint_name2id(self.dishwasher._joint_names["rack"])]
        return any(
            model.geom_bodyid[g] == rack and normal[2] > 0.3
            for g, _, normal in contacts(self, "plate")
        )

    def _check_success(self):
        if not getattr(self, "dev_ready", False):
            return False
        d = self.sim.data
        idx = self.obj_body_id["plate"]
        basis = d.get_site_xmat("exec_slot")
        p = local_position(self, "plate", d.get_site_xpos("exec_slot"), basis)
        axis = basis.T @ d.body_xmat[idx].reshape(3, 3)[:, 2]
        bottom = p[2] - self.plate_radius * np.sqrt(max(0.0, 1 - axis[2] ** 2))
        return bool(
            abs(p[0]) < 0.010
            and abs(p[1]) < 0.036
            and abs(axis[0]) > np.cos(np.deg2rad(9))
            and -0.009 < bottom < 0.017
            and self.rack_support()
            and released_and_still(self, "plate")
        )


def teacher(entry):
    if entry.entry_id == "RC-E-Slot":
        return None
    if entry.entry_id == "RC-E3":
        return ROOT / "CoffeeSetupMug_3.npz"
    if entry.entry_id == "RC-E-Straw":
        return ROOT / "DeliverStraw_0.npz"
    return ASSETS / f"{entry.base_task}_0.npz"


def reset_execution(adapter, entry, settings):
    import mujoco

    env = adapter.env
    env.dev_ready = False
    rng = np.random.default_rng([settings["layout_seed"], 1897])
    offset = rng.uniform(-0.012, 0.012)
    env.target_offset = -0.010 + offset * 0.55
    path = teacher(entry)
    if path:
        with np.load(path) as src:
            env.set_ep_meta(json.loads(str(src["meta"])))
            env.reset()
            xml = gzip.decompress(src["model"].tobytes()).decode()
            initial = src["initial"]
    else:
        env.reset()
        xml = env.model.get_xml()
        initial = env.sim.get_state().flatten().copy()
    root = ET.fromstring(env.edit_model_xml(xml))
    for flag in root.findall(".//flag"):
        flag.attrib.pop("sleep", None)
    if settings.get("shallow_pan"):
        shallow_pan(env, root)
    env.edit_fixture(root, settings["value"])
    # The native compiler uses collision group 0 for inferred mass. Render an
    # identical non-contact visual, following the native asset convention.
    for body in root.iter("body"):
        for geom in body.findall("geom"):
            if geom.get("name", "").startswith(
                ("exec_cup_", "exec_lid", "exec_straw_extension", "exec_guide_")
            ):
                geom.set("group", "0")
                visual = deepcopy(geom)
                visual.attrib.update(
                    name=geom.get("name") + "_visual",
                    group="1",
                    contype="0",
                    conaffinity="0",
                    mass="0",
                )
                body.append(visual)
    env.reset_from_xml_string(ET.tostring(root, encoding="unicode"))
    env.sim.set_state_from_flattened(initial)
    env.sim.forward()
    d, m = env.sim.data, env.sim.model
    move = {"RC-E-Pour": "plate", "RC-E-Straw": "glass_cup"}.get(entry.entry_id)
    if move:
        j = env.objects[move].joints[0]
        q = d.get_joint_qpos(j).copy()
        q[0] += offset
        d.set_joint_qpos(j, q)
        env.sim.forward()
    if isinstance(env, DevMug):
        # The central ray can pass between the two native drip-tray rails.
        # Find the highest native support under the entire pad footprint.
        pad = m.body_mocapid[m.body_name2id("rc_support")]
        pos = d.mocap_pos[pad].copy()
        pos[:2] += [-0.012, offset]
        d.mocap_pos[pad] = [0, 0, -10]
        env.sim.forward()
        heights = []
        for x in np.linspace(-0.04, 0.04, 9):
            for y in np.linspace(-0.04, 0.04, 9):
                if np.hypot(x, y) > 0.044:
                    continue
                start = pos + [x, y, 0.065]
                hit = np.array([-1], dtype=np.int32)
                dist = mujoco.mj_ray(
                    m._model,
                    d._data,
                    start,
                    np.array([0.0, 0.0, -1]),
                    np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
                    1,
                    -1,
                    hit,
                )
                if dist >= 0 and (m.geom_id2name(hit[0]) or "").startswith(
                    env.coffee_machine.naming_prefix
                ):
                    heights.append(start[2] - dist)
        if not heights:
            raise ValueError("No native drip tray under pad")
        d.mocap_pos[pad] = [pos[0], pos[1], max(heights) + env.support_height / 2]
        env.sim.forward()
    if isinstance(env, DevSpout):
        j = m.joint_name2id(env.spout_joint)
        anchor = d.xanchor[j].copy()
        rel = d.get_site_xpos(env.outlet) - anchor
        target = anchor + Rotation.from_euler("z", -0.48 + 10 * offset).apply(rel)
        start = np.r_[target[:2], anchor[2] - 0.03]
        hit = np.array([-1], dtype=np.int32)
        dist = mujoco.mj_ray(
            m._model,
            d._data,
            start,
            np.array([0.0, 0.0, -1]),
            np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
            1,
            env.obj_body_id["distr_sink"],
            hit,
        )
        if dist < 0 or not (m.geom_id2name(hit[0]) or "").startswith(env.sink.naming_prefix):
            raise ValueError(f"Target cup has no basin support: {hit}")
        joint = env.objects["distr_sink"].joints[0]
        d.set_joint_qpos(joint, np.r_[start - [0, 0, dist - 0.001], [1, 0, 0, 0]])
        d.set_joint_qvel(joint, np.zeros(6))
        env.sim.forward()
    env.dev_ready = False
    cams = [env._observables[c + "_image"] for c in adapter.capabilities.cameras]
    for c in cams:
        c.set_enabled(False)
    try:
        if isinstance(env, DevSlot):
            env.plate_radius = np.ptp(np.asarray(env.objects["plate"].get_bbox_points())[:, 0]) / 2
            # Rack travel changes the arm-to-slot pose while preserving the guide angle.
            env.dishwasher.slide_rack(env, value=0.92 + offset * 4)
            env.sim.forward()
            prepare_plate(adapter, 0)
        elif isinstance(env, DevSpout):
            for _ in range(20):
                env.step(np.zeros(env.action_dim))
            env.cup_anchor = d.body_xpos[env.obj_body_id["distr_sink"]].copy()
        elif isinstance(env, DevStraw) and settings.get("insertion_only"):
            with np.load(path) as src:
                for cmd in src["native"][:998]:
                    env.step(cmd)
            if not OU.check_obj_grasped(env, "straw"):
                raise RuntimeError("The native preparation did not produce a held straw")
            env.timestep = 0
            env.done = False
        elif isinstance(env, DevSpatula):
            # Two vegetables are placed in the pot by the original demonstrator.
            # The agent starts before the tool has moved the target.
            with np.load(path) as src:
                for cmd in src["native"][:560]:
                    env.step(cmd)
            env.prev_food = d.body_xpos[env.obj_body_id["veg1"]].copy()
            env.food_touched = env.food_pushed = False
        elif isinstance(env, DevPour):
            env.pan_z = d.body_xpos[env.obj_body_id["vegetable_container"], 2]
            env.pan_was_lifted = False
        env.dev_ready = True
    finally:
        for c in cams:
            c.set_enabled(True)
    return env._get_observations(force_update=True)
