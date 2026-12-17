"""Adapt robosuite's robot observations to the policy quaternion convention."""

import numpy as np

from xsteer.platform import ResetObject, workspace_supported


def reset_objects(env, movable, fixtures, *, workspace_geoms=()):
    """Read upward support contacts and world-frame body velocities from MuJoCo."""
    import mujoco

    sim = env.sim
    model, data = sim.model._model, sim.data._data
    roots = set(movable.values()) | fixtures
    owners = {}
    for body in range(1, model.nbody):
        owners[body] = body if body in roots else owners.get(int(model.body_parentid[body]))
    # A workspace surface may be an individual geom attached to the world.
    geom_support = {sim.model.geom_name2id(name): ("geom", name) for name in workspace_geoms}
    geom_owners = [
        geom_support.get(i, owners.get(body)) for i, body in enumerate(model.geom_bodyid)
    ]
    contacts = set()
    for contact in data.contact:
        if contact.efc_address < 0:
            continue
        first, second = (geom_owners[i] for i in contact.geom)
        if first is None or second is None or abs(contact.frame[2]) < 0.3:
            continue
        upper, lower = (second, first) if contact.frame[2] > 0 else (first, second)
        contacts.add((upper, lower))
    supported = workspace_supported(contacts, fixtures | set(geom_support.values()))
    objects = {}
    for name, body in movable.items():
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
        objects[name] = ResetObject(
            supported=body in supported and bool(np.isfinite(data.xpos[body]).all()),
            linear_speed=float(np.linalg.norm(velocity[3:])),
            angular_speed=float(np.linalg.norm(velocity[:3])),
        )
    return objects


def kitchen_reset_objects(env, *, workspace_geoms=()):
    from robocasa.models.fixtures.others import Wall

    fixtures = {
        env.sim.model.body_name2id(fixture.root_body)
        for fixture in env.fixtures.values()
        if not isinstance(fixture, Wall)
    }
    return reset_objects(env, env.obj_body_id, fixtures, workspace_geoms=workspace_geoms)


def normalize_policy_quaternions(obs, observables):
    """Convert robot quaternion fields in place and rebuild the packed proprio vector."""
    for key, value in obs.items():
        if key.endswith(("_quat", "_quat_site")):
            obs[key] = value[[3, 0, 1, 2]]
    packed = "robot0_proprio-state"
    if packed in obs:
        # Match robosuite's concatenation order and include the converted fields.
        obs[packed] = np.concatenate(
            [
                np.atleast_1d(obs[key])
                for key, sensor in observables.items()
                if sensor.modality == "robot0_proprio" and key in obs
            ],
            axis=-1,
        )
