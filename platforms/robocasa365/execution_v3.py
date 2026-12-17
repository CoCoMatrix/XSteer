"""Kitchen execution tasks for the independent V3 review suite."""

from pathlib import Path
from xml.etree import ElementTree as ET

import mujoco
import numpy as np
from robocasa.utils import object_utils as OU
from scipy.spatial.transform import Rotation

from . import execution_v2 as base
from .execution_v2 import fmt, ring
from .execution_v3_rack import DevExecutionV3Slot
from .tasks.ep_physics import released_and_still, supported_by

LEVELS = {
    "RC-E-Pour": ("sliding_friction", (0.12, 0.45, 0.95)),
    "RC-E-Spatula": ("shaft_extension_m", (0, 0.025, 0.05)),
    "RC-E-Spout": ("spout_extension_m", (-0.035, 0, 0.035)),
    "RC-E-Straw": ("tip_offset_m", (-0.012, 0, 0.012)),
    "RC-E-Slot": ("slot_angle_deg", (-15, 0, 15)),
}


def conditions(entry, seed, kwargs):
    key = entry.entry_id
    name, levels = LEVELS[key]
    level = kwargs.pop(
        "execution_level",
        int(np.random.default_rng([9815, list(LEVELS).index(key), seed]).integers(3)),
    )
    if type(level) is not int or level not in range(3):
        raise ValueError(level)
    result = dict(
        parameter=name,
        value=levels[level],
        level=level,
        layout_seed=kwargs.pop("layout_seed", seed),
    )
    if key == "RC-E-Straw":
        result["insertion_only"] = kwargs.pop("insertion_only", True)
    if key == "RC-E-Pour":
        result["shallow_pan"] = True
    return result


class DevExecutionV3Pour(base.DevPour):
    def edit_fixture(self, root, value):
        super().edit_fixture(root, value)
        body = root.find(".//body[@name='plate_main']")
        for node in list(body):
            if node.tag in ("body", "geom", "inertial"):
                body.remove(node)
        ET.SubElement(
            body,
            "geom",
            name="plate_floor",
            type="cylinder",
            size=".074 .003",
            pos="0 0 .002",
            group="1",
            rgba=".79 .84 .77 1",
            mass=".18",
        )
        ET.SubElement(
            body, "inertial", pos="0 0 .002", mass=".26", diaginertia=".00039 .00039 .00072"
        )
        ring(body, "plate_rim", 0.069, 0.074, 0.021, 0.004, ".79 .84 .77 1")

    def food_inside(self):
        m, d = self.sim.model, self.sim.data
        b = self.obj_body_id["plate"]
        # Test every vertex of the native lemon wedge collision hull. Convexity
        # of the bowl opening makes this sufficient for the entire solid.
        g = m.geom_name2id("vegetable_g2")
        mesh = m.geom_dataid[g]
        start = m.mesh_vertadr[mesh]
        verts = m.mesh_vert[start : start + m.mesh_vertnum[mesh]]
        world = verts @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
        local = (world - d.body_xpos[b]) @ d.body_xmat[b].reshape(3, 3)
        return bool(
            np.max(np.linalg.norm(local[:, :2], axis=1)) <= 0.0695 and np.min(local[:, 2]) > -0.001
        )

    def _check_success(self):
        return bool(
            getattr(self, "dev_ready", False)
            and self.food_inside()
            and supported_by(self, "vegetable", "plate_")
            and not self._robot_touched_food
            and self.pan_was_lifted
            and self._check_obj_location_on_stove("vegetable_container")
            and released_and_still(self, "vegetable_container")
            and released_and_still(self, "vegetable")
        )


class DevExecutionV3Spatula(base.DevSpatula):
    def edit_fixture(self, root, value):
        super().edit_fixture(root, value)
        pot = root.find(".//body[@name='pot_main']")
        # Shorten the upper walls and handles of the native pot together, keeping
        # the cooking surface and the lower collision hulls at their native height.
        for mesh in root.findall("./asset/mesh"):
            if mesh.get("name", "").startswith("pot_"):
                scale = base.vec(mesh, "scale")

                def skillet(point, scale=scale):
                    xyz = point * scale
                    xyz[2] -= 0.70 * max(xyz[2] - 0.034, 0.0)
                    return xyz / scale

                mesh.set("file", str(base.deform_obj(self, Path(mesh.get("file")), skillet)))
        marker = pot.find("geom[@name='exec_goal_marker']")
        marker.attrib.update(
            type="box", pos="0 0 .009", size=".0015 .069 .0005", rgba=".80 .70 .49 1"
        )
        pot.find("geom[@name='pot_g0']").attrib.update(rgba=".49 .49 .46 1")
        pot.find("geom[@name='pot_g0']").attrib.pop("material", None)
        for side in (-1, 1):
            ET.SubElement(
                pot,
                "geom",
                name=f"enamel_line_{side}",
                type="capsule",
                fromto=fmt([0, side * 0.068, 0.008, 0, side * 0.102, 0.014]),
                size=".0015",
                group="1",
                mass="0",
                contype="0",
                conaffinity="0",
                rgba=".85 .69 .36 1",
            )
        goal = pot.find("site[@name='exec_food_goal']")
        goal.attrib.update(pos="-.040 0 .009", rgba="0 0 0 0")

    def half_coordinate(self, n):
        d = self.sim.data
        i = self.obj_body_id["pot"]
        return float(
            (d.body_xmat[i].reshape(3, 3).T @ (d.body_xpos[self.obj_body_id[n]] - d.body_xpos[i]))[
                0
            ]
        )

    def _check_success(self):
        return bool(
            getattr(self, "dev_ready", False)
            and self.food_pushed
            and not self.food_touched
            and self.half_coordinate("veg1") < -0.008
            and self.half_coordinate("veg2") > 0.0
            and all(
                OU.check_obj_in_receptacle(self, n, "pot") and released_and_still(self, n)
                for n in ("veg1", "veg2")
            )
        )


class DevExecutionV3Spout(base.DevSpout):
    def edit_fixture(self, root, value):
        super().edit_fixture(root, value)
        # Slide-out basket installed on the sink's adjoining metal drainboard.
        # Move its entire body with its native joint, visible mesh and collisions.
        basket = root.find(f".//body[@name='{self.sink.naming_prefix}Shelf001']")
        basket.set(
            "pos", fmt(np.fromstring(basket.get("pos", "0 0 0"), sep=" ") + [0.61, 0, 0.085])
        )
        body = next(
            b for b in root.iter("body") if b.find(f"site[@name='{self.outlet}']") is not None
        )
        site = body.find(f"site[@name='{self.outlet}']")
        self.nozzle_local = base.vec(site, "pos") + [0, 0, base.vec(site, "size")[1]]
        # Keep the native handle and nozzle; clip a visible stream at the first physical surface.
        ET.SubElement(
            body,
            "geom",
            name="running_water",
            type="cylinder",
            size=".004 .12",
            pos=fmt(self.nozzle_local - [0, 0, 0.12]),
            group="1",
            mass="0",
            contype="0",
            conaffinity="0",
            rgba=".22 .71 .94 .78",
        )

    def flow(self, offset=(0.0, 0.0)):
        m, d = self.sim.model, self.sim.data
        tip = self.outlet_position()
        g = m.geom_name2id("running_water")
        body = m.geom_bodyid[g]
        hit = np.array([-1], dtype=np.int32)
        distance = mujoco.mj_ray(
            m._model,
            d._data,
            tip + [*offset, -0.003],
            np.array([0.0, 0.0, -1.0]),
            np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8),
            1,
            body,
            hit,
        )
        return tip, max(0.0, distance + 0.003), int(hit[0])

    def sync_stream(self):
        if not getattr(self, "water_ready", False):
            return
        m, d = self.sim.model, self.sim.data
        tip, length, _ = self.flow()
        length = min(
            length,
            *(
                self.flow(offset)[1]
                for offset in ((-0.004, 0), (0.004, 0), (0, -0.004), (0, 0.004))
            ),
        )
        g = m.geom_name2id("running_water")
        body = m.geom_bodyid[g]
        on = self.sink.get_handle_state(self)["water_on"]
        m.site_rgba[m.site_name2id(self.outlet), 3] = 0
        m.geom_rgba[g, 3] = 0.78 if on else 0
        m.geom_size[g, 1] = max(0.0001, length / 2)
        center = tip - [0, 0, length / 2]
        m.geom_pos[g] = d.body_xmat[body].reshape(3, 3).T @ (center - d.body_xpos[body])
        d.geom_xpos[g] = center

    def update_state(self):
        super().update_state()
        self.sync_stream()

    def _update_observables(self, *args, **kwargs):
        self.sync_stream()
        return super()._update_observables(*args, **kwargs)

    def _check_success(self):
        if not getattr(self, "water_ready", False) or not super()._check_success():
            return False
        tip, length, hit = self.flow()
        m, d = self.sim.model, self.sim.data
        cup = self.obj_body_id["distr_sink"]
        mouth = d.body_xpos[cup] + d.body_xmat[cup].reshape(3, 3)[:, 2] * 0.056
        spout = m.jnt_bodyid[m.joint_name2id(self.spout_joint)]
        return bool(
            self.sink.get_handle_state(self)["water_on"]
            and hit >= 0
            and m.geom_id2name(hit) == "exec_cup_floor"
            and all(
                self.flow(offset)[2] == hit
                for offset in ((-0.004, 0), (0.004, 0), (0, -0.004), (0, 0.004))
            )
            and np.linalg.norm(tip[:2] - mouth[:2]) + 0.004 < 0.032
            and tip[2] - length < mouth[2]
            and not any(
                spout in m.geom_bodyid[[c.geom1, c.geom2]]
                and any(
                    (m.geom_id2name(g) or "").startswith(("robot0", "gripper"))
                    for g in (c.geom1, c.geom2)
                )
                for c in d.contact[: d.ncon]
            )
        )


class DevExecutionV3Straw(base.DevStraw):
    def edit_fixture(self, root, value):
        super().edit_fixture(root, 0.0)
        straw = root.find(".//body[@name='straw_main']")
        tip = straw.find("site[@name='exec_tip']")
        y = base.vec(tip, "pos")[1]
        # An offset drinking straw has a short bend then a straight insertable end.
        for n, start, end in [
            ("bend", [0, y + 0.004, 0], [value, y - 0.013, 0]),
            ("end", [value, y - 0.013, 0], [value, y - 0.048, 0]),
        ]:
            ET.SubElement(
                straw,
                "geom",
                name="exec_straw_extension_" + n,
                type="capsule",
                group="1",
                fromto=fmt(np.r_[start, end]),
                size=".0028",
                rgba=".82 .68 .45 1",
                density="310",
            )
        tip.set("pos", fmt([value, y - 0.0508, 0]))
        ET.SubElement(
            straw,
            "site",
            name="exec_bend_start",
            pos=fmt([0, y + 0.004, 0]),
            size=".001",
            rgba="0 0 0 0",
        )
        cup = root.find(".//body[@name='glass_cup_main']")
        for g in cup.iter("geom"):
            if g.get("material") and g.get("group") == "1":
                g.attrib.pop("material", None)
                g.set("rgba", ".71 .84 .86 .35")
        ET.SubElement(
            straw,
            "site",
            name="exec_elbow",
            pos=fmt([value, y - 0.013, 0]),
            size=".001",
            rgba="0 0 0 0",
        )

    def _check_success(self):
        if not getattr(self, "dev_ready", False):
            return False
        d = self.sim.data
        c = self.obj_body_id["glass_cup"]
        rot = d.body_xmat[c].reshape(3, 3)
        line = [
            rot.T @ (d.get_site_xpos(s) - d.body_xpos[c])
            for s in ("exec_tip", "exec_elbow", "exec_bend_start", "exec_tail")
        ]
        if line[0][2] > line[-1][2]:
            line.reverse()
        if (
            line[0][2] > self.lid_z - 0.022
            or line[0][2] < -0.052
            or line[-1][2] < self.lid_z + 0.005
        ):
            return False
        for z in (max(line[0][2], self.lid_z - 0.028), self.lid_z, self.lid_z + 0.004):
            for low, high in zip(line[:-1], line[1:], strict=True):
                if low[2] <= z <= high[2] and high[2] - low[2] > 0.0001:
                    xy = (low + (high - low) * (z - low[2]) / (high[2] - low[2]))[:2]
                    normals = np.column_stack(
                        [np.cos(np.arange(24) * np.pi / 12), np.sin(np.arange(24) * np.pi / 12)]
                    )
                    if max(normals @ xy) + 0.0028 > 0.0115:
                        return False
                    break
            else:
                return False
        return bool(
            rot[2, 2] > 0.97 and all(released_and_still(self, n) for n in ("straw", "glass_cup"))
        )


def aim_work_camera(env, point, fovy, side):
    # Fixed mount calibrated to this kitchen work surface, shared across all
    # levels and both episodes. The camera moves normally with the robot.
    m, d = env.sim.model, env.sim.data
    idx = m.camera_name2id("robot0_agentview_" + side)
    body = m.cam_bodyid[idx]
    if side == "right":
        m.cam_pos[idx, 2] += 0.15
        env.sim.forward()
    back = d.cam_xpos[idx] - np.asarray(point)
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1.0], back)
    right /= np.linalg.norm(right)
    orient = np.column_stack([right, np.cross(back, right), back])
    m.cam_quat[idx] = np.roll(
        Rotation.from_matrix(d.body_xmat[body].reshape(3, 3).T @ orient).as_quat(), 1
    )
    m.cam_fovy[idx] = fovy
    env.sim.forward()


def reset_execution(adapter, entry, settings):
    env = adapter.env
    if isinstance(env, DevExecutionV3Slot):
        return env.prepare(adapter, settings)
    env.water_ready = False
    base.reset_execution(adapter, entry, settings)
    d = env.sim.data
    if isinstance(env, DevExecutionV3Pour):
        j = env.objects["plate"].joints[0]
        q = d.get_joint_qpos(j).copy()
        q[:2] += [-0.060, -0.030]
        d.set_joint_qpos(j, q)
        env.sim.forward()
    if isinstance(env, DevExecutionV3Spatula):
        delta = np.random.default_rng([settings["layout_seed"], 507]).uniform(-0.012, 0.012, 2)
        for n in ("pot", "veg1", "veg2"):
            j = env.objects[n].joints[0]
            q = d.get_joint_qpos(j).copy()
            q[:2] += delta
            d.set_joint_qpos(j, q)
        j = env.objects["veg2"].joints[0]
        q = d.get_joint_qpos(j).copy()
        q[:3] += d.body_xmat[env.obj_body_id["pot"]].reshape(3, 3) @ [0.025, 0.008, 0]
        d.set_joint_qpos(j, q)
        env.sim.forward()
        env.prev_food = d.body_xpos[env.obj_body_id["veg1"]].copy()
    if isinstance(env, DevExecutionV3Spout):
        j = env.sink.naming_prefix + "handle_joint"
        # Begin with the running tap inside the native handle limits.
        jid = env.sim.model.joint_name2id(j)
        lo, hi = env.sim.model.jnt_range[jid]
        d.set_joint_qpos(j, lo + 0.98 * (hi - lo))
        d.set_joint_qvel(j, 0.0)
        env.sim.forward()
        env.water_ready = True
        env.update_state()
    if isinstance(env, DevExecutionV3Straw):
        # Lift the physically held straw vertically before traversing the lid.
        from .policy_io import RoboCasa365PolicyIO

        io = RoboCasa365PolicyIO(adapter)
        goal = io.frames().eef_pos.copy() + [0, 0, 0.10]
        cams = [env._observables[c + "_image"] for c in adapter.capabilities.cameras]
        for c in cams:
            c.set_enabled(False)
        try:
            for _ in range(42):
                frame = io.frames()
                cmd = np.zeros(env.action_dim)
                cmd[:3] = np.clip(28 * frame.controller_rot.T @ (goal - frame.eef_pos), -0.65, 0.65)
                cmd[6], cmd[-1] = 1, -1
                env.step(cmd)
        finally:
            for c in cams:
                c.set_enabled(True)
        if not OU.check_obj_grasped(env, "straw"):
            raise RuntimeError("Straw slipped during vertical lift")
        env.timestep = 0
        env.done = False
    mounts = {
        "RC-E-Spatula": ([0.18, -4.54, 0.99], 26),
        "RC-E-Spout": ([3.52, -1.39, 1.01], 38),
        "RC-E-Straw": ([-0.26, -4.47, 1.06], 30),
    }
    if entry.entry_id in mounts:
        side = "left" if isinstance(env, DevExecutionV3Spout) else "right"
        aim_work_camera(env, *mounts[entry.entry_id], side)
    env.timestep = 0
    env.done = False
    return env._get_observations(force_update=True)
