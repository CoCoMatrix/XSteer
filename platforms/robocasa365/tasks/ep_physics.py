"""Read current MuJoCo contacts for tabletop placement evaluation."""

import numpy as np


def contacts(env, name):
    """Yield the other geom, contact point and normal pointing into the object."""
    model, data = env.sim.model, env.sim.data
    root = env.obj_body_id[name]
    for contact in data.contact[: data.ncon]:
        a, b = contact.geom1, contact.geom2
        bodies = model.body_rootid[model.geom_bodyid[[a, b]]]
        if bodies[0] == root and bodies[1] != root:
            yield b, contact.pos, -contact.frame[:3]
        elif bodies[1] == root and bodies[0] != root:
            yield a, contact.pos, contact.frame[:3]


def released_and_still(env, name):
    model, data = env.sim.model, env.sim.data
    velocity = data.get_joint_qvel(env.objects[name].joints[0])
    return (
        np.linalg.norm(velocity[:3]) < 0.025
        and np.linalg.norm(velocity[3:]) < 0.35
        and not any(
            model.body_id2name(model.geom_bodyid[g]).startswith(("gripper", "robot0"))
            for g, _, _ in contacts(env, name)
        )
    )


def supported_by(env, name, prefix, height=None):
    model = env.sim.model
    for geom, point, normal in contacts(env, name):
        if normal[2] < 0.3 or not (model.geom_id2name(geom) or "").startswith(prefix):
            continue
        if height is None or abs(point[2] - height) < 0.012:
            return True
    return False
