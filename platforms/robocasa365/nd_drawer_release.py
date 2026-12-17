"""Release-gated drawer regression, using the frozen D2 force and timing."""

from .nd_disturbance_v2 import DisturbanceV2

TAG = "disturbance:rc-drawer-release-v3"


class DrawerReleaseDisturbance(DisturbanceV2):
    def __init__(self, env, task):
        if task != "OpenDrawer":
            raise ValueError("The release-gated disturbance requires OpenDrawer")
        super().__init__(env, task)
        self.record["version"] = TAG
        model = env.sim.model
        (joint,) = env.drawer.door_joint_names
        moving = int(model.jnt_bodyid[model.joint_name2id(joint)])
        bodies = {moving}
        for body in range(moving + 1, model.nbody):
            if model.body_parentid[body] in bodies:
                bodies.add(body)
        drawer_geoms = [
            g
            for g in range(model.ngeom)
            if model.geom_bodyid[g] in bodies
            and (model.geom_contype[g] or model.geom_conaffinity[g])
        ]
        gripper = env.robots[0].gripper["right"]
        hand_geoms = [model.geom_name2id(g) for g in gripper.contact_geoms]
        self.clearance_pairs = [(a, b) for a in drawer_geoms for b in hand_geoms]
        self.finger_joints = gripper.joints
        if not self.clearance_pairs:
            raise ValueError("Missing drawer or gripper collision geometry")

    def step(self, action):
        import mujoco

        previous_qualified = self.record["trigger_eligible"]
        result = super().step(action)
        if self.target is None:
            sim = self.env.sim
            finger_gap = sum(abs(sim.data.get_joint_qpos(j)) for j in self.finger_joints)
            clear = (
                self.eligible is not None
                and not result[1]
                and finger_gap >= 0.055
                and all(
                    mujoco.mj_geomDistance(sim.model._model, sim.data._data, a, b, 0.05, None)
                    >= 0.04
                    for a, b in self.clearance_pairs
                )
            )
            self.clear_ticks = self.clear_ticks + 1 if clear else 0
            if self.clear_ticks < 3:
                self.eligible = None
            self.record["trigger_eligible"] = previous_qualified or self.eligible is not None
        return result


class OneWayDrawerDisturbance(DrawerReleaseDisturbance):
    """A closing push with passive viscous braking; the actuator never assists opening."""

    def __init__(self, env, task):
        super().__init__(env, task)
        self.record["version"] = "disturbance:rc-drawer-release-v3.1"

    def _act(self, action):
        from .nd_disturbance_v2 import CLOSING_PULSES, added_force

        model, data = self.env.sim.model, self.env.sim.data
        dof = model.get_joint_qvel_addr(self.target)
        q = float(data.get_joint_qpos(self.target))
        before = self.before["opening"][self.target]
        opening = self.last["opening"][self.target]
        # Use the same 22 percentage-point target, 52 N limit and 8-step window.
        # Integrate damping inside the native solver. A sampled bidirectional servo
        # can inject opening velocity into an unloaded, light drawer.
        travel = (q - self.initial_q[self.target]) / max(opening, 0.01)
        distance = max(0.0, opening - max(0.05, before - 0.22)) * abs(travel)
        force = min(CLOSING_PULSES[self.task][0], 170.0 * min(0.55, 8.0 * distance))
        if q > self.initial_q[self.target]:
            force = -force
        with added_force(model.dof_damping, dof, 170.0), added_force(data.qfrc_applied, dof, force):
            return self.env.step(action)
