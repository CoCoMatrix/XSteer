"""Place the lower bowl first, then attempt to stack the smaller bowl inside."""

from robocasa.utils import object_utils as OU

from .ep_plate import servo
from .policy_io import RoboCasa365PolicyIO


def stack_inside(adapter, actions, observe):
    env = adapter.env
    frames = RoboCasa365PolicyIO(adapter)

    def pos(name):
        return env.sim.data.body_xpos[env.obj_body_id[name]].copy()

    initial = frames.frames()
    initial_pos = initial.eef_pos.copy()
    initial_rot = initial.eef_rot.copy()
    for i, action in enumerate(actions):
        if i == 99:
            hand = frames.frames()
            rotation = hand.eef_rot.copy()
        cmd = action.copy()
        if i < 235:
            cmd[6] = -1
        env.step(cmd)
        observe()
    if not OU.obj_inside_of(env, "bowl2", env.cab):
        return "lower bowl outside"
    # Return the open hand to the counter. Desk and cabinet share this base stance.
    current = frames.frames().eef_pos.copy()
    outward = env.sim.data.get_body_xmat("ep_insert") @ [0, -1, 0]
    servo(adapter, current + 0.18 * outward, rotation, -1, 60, observe)
    servo(adapter, initial_pos, initial_rot, -1, 95, observe)
    for command in actions[:138]:
        env.step(command)
        observe()
    if not env._check_grasp(env.robots[0].gripper, env.objects["bowl1"]):
        return "second bowl grasp missed"
    hand_offset = frames.frames().eef_pos - pos("bowl1")
    above = pos("bowl2") + hand_offset + [0, 0, 0.13]
    servo(adapter, above + 0.22 * outward, rotation, 1, 80, observe)
    servo(adapter, above, rotation, 1, 85, observe)
    servo(adapter, above - [0, 0, 0.10], rotation, 1, 70, observe)
    return "attempted in-cabinet stack"
