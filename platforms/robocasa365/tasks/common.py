"""Shared physical predicates and state-placement diagnostics for draft tasks."""

from itertools import product
from pathlib import Path

import numpy as np
from robocasa.models import assets_root
from robocasa.utils import object_utils as OU
from robosuite.utils.transform_utils import convert_quat, mat2quat, quat2mat


def mesh(category):
    # Fixed same-category mesh: same seed/instance comparisons must not hide shape changes.
    from robocasa.models.objects.kitchen_object_utils import OBJ_CATEGORIES

    paths = OBJ_CATEGORIES[category]["objaverse"].mjcf_paths
    if not paths:
        raise FileNotFoundError(f"Install official objaverse assets for {category}")
    preferred = Path(assets_root) / f"objects/objaverse/{category}/{category}_1/model.xml"
    return str(preferred) if str(preferred) in paths else sorted(paths)[0]


def pose(env, name):
    i = env.obj_body_id[name]
    return np.r_[env.sim.data.body_xpos[i], env.sim.data.body_xquat[i]].copy()


def footprint(env, name):
    current = pose(env, name)
    return np.asarray(
        env.objects[name].get_bbox_points(trans=current[:3], rot=current[[4, 5, 6, 3]])
    )[:, :2]


def geoms(env, fixture):
    names = set(fixture.contact_geoms)
    if hasattr(fixture, "worldbody"):
        names.update(g.get("name") for g in fixture.worldbody.iter("geom") if g.get("name"))
    return {env.sim.model.geom_name2id(n) for n in names}


def cabinet_success(env, name, fixture):
    return OU.obj_inside_of(env, name, fixture) and OU.gripper_obj_far(env, name)


def sink_to_counter_placement(env, name, container):
    return OU.check_obj_in_receptacle(env, name, container) and env.check_contact(
        env.objects[container], env.counter
    )


def sink_to_counter_success(env, name, container="container"):
    return sink_to_counter_placement(env, name, container) and OU.gripper_obj_far(env, name)


def place_in_receptacle(env, name, container, quat=None):
    receptacle = env.objects[container]
    point = pose(env, container)[:3]
    point[2] += receptacle.top_offset[2]
    place(env, name, point, quat=quat)


def local_to_world(fixture, point):
    c, s = np.cos(fixture.rot), np.sin(fixture.rot)
    return np.array(fixture.pos) + np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array(point)


def region_point(env, fixture, kind="counter"):
    kw = {"ref": getattr(env, "anchor", None)} if kind == "counter" else {}
    if kind == "stove":
        kw = {"locs": [env.burner]}
    regions = fixture.get_reset_regions(env, **kw)
    if not regions:
        raise ValueError(f"No reset regions in {fixture.name}")
    # widest legal support for diagnostics; not a robot motion planner.
    reg = max(regions.values(), key=lambda r: np.prod(r["size"]))
    offset = np.array(reg["offset"], dtype=float).copy()
    if kind == "counter":
        offset[1] -= max(0.0, reg["size"][1] / 2 - 0.13)
    return local_to_world(fixture, offset)


def place(env, name, point, quat=None):
    quat = np.array([1.0, 0, 0, 0] if quat is None else quat)
    obj = env.objects[name]
    rot = quat2mat(convert_quat(quat, to="xyzw"))
    bottom = min((rot @ v)[2] for v in obj.get_bbox_points())
    pos = np.array(point, dtype=float).copy()
    pos[2] -= bottom
    pos[2] += 0.002
    env.sim.data.set_joint_qpos(obj.joints[0], np.r_[pos, quat])
    env.sim.data.set_joint_qvel(obj.joints[0], np.zeros(6))
    env.sim.forward()


class SettledReset:
    """Retain the settled starting state used by the custom tasks."""

    def _reset_internal(self):
        self._ready = False
        super()._reset_internal()
        self.sim.forward()
        action = np.zeros(self.action_dim)
        for _ in range(100):
            first = True
            for _ in range(int(self.control_timestep / self.model_timestep)):
                self.sim.step1()
                self._pre_action(action, first)
                self.sim.step2()
                first = False
        self.sim.forward()
        self._after_settle()
        self._ready = True

    def _after_settle(self):
        pass


def put_in_gripper(env, name, pinch, handle=False):
    """Set a diagnostic grasp pose with actual bilateral fingerpad contacts."""
    sim = env.sim
    robot = env.robots[0]
    gripper = robot.gripper["right"]
    obj = env.objects[name]
    pads = [gripper.important_geoms[side][0] for side in ("left_fingerpad", "right_fingerpad")]
    pad_ids = [sim.model.geom_name2id(pad) for pad in pads]
    rot = sim.data.site_xmat[robot.eef_site_id["right"]].reshape(3, 3).copy()
    # Align the handle's thin X axis with the closing direction; the mug extends
    # forward from the fingertip pads along +Z.
    orientations = (rot[:, [1, 2, 0]], rot[:, [1, 0, 2]]) if handle else (rot, np.eye(3))
    for width, matrix, depth in product(
        (0.004, 0.012, 0.022, 0.029), orientations, (0, 0.01, -0.01)
    ):
        matrix = matrix.copy()
        matrix[:, 2] *= np.linalg.det(matrix)
        for joint, sign in zip(gripper.joints, (1, -1), strict=True):
            sim.data.set_joint_qpos(joint, sign * width)
            sim.data.set_joint_qvel(joint, 0)
        sim.forward()
        center = sim.data.geom_xpos[pad_ids].mean(axis=0)
        xyz = center - matrix @ pinch + depth * rot[:, 2]
        quat = mat2quat(matrix)[[3, 0, 1, 2]]
        sim.data.set_joint_qpos(obj.joints[0], np.r_[xyz, quat])
        sim.data.set_joint_qvel(obj.joints[0], np.zeros(6))
        sim.forward()
        object_geoms = env._handle_geoms if hasattr(env, "_handle_geoms") else obj
        if env._check_grasp(gripper, object_geoms):
            return
    raise RuntimeError(f"Could not construct a contact-valid grasp for {name}")


def solve_placement(adapter, entry):
    """State placement only; orientations are searched, robot feasibility is not asserted."""
    env = adapter.env
    state = env.sim.get_state().flatten().copy()
    history = env.get_task_history()
    for yaw in (0.0, np.pi / 2, np.pi, -np.pi / 2):
        env.sim.set_state_from_flattened(state)
        env.sim.forward()
        env.set_task_history(history)
        quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        if env.spec.get("change") == "sideways":
            put_in_gripper(env, env.target_name, [0, -0.053, 0], handle=True)
            adapter.step(adapter.noop_action())
        containers = env.goal_containers()
        if containers:
            place_in_receptacle(env, env.target_name, containers[0], quat=quat)
        else:
            place(env, env.target_name, env.goal_point(), quat=quat)
        for _ in range(60):
            adapter.step(adapter.noop_action())
            if env._check_success():
                return
