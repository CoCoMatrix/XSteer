"""Isolated MPLib bridge for the pinned RoboTwin cuRobo-shaped interface.

Installed only in the process using this adapter, never in the upstream checkout.
The planner checks robot self collision and the table; task-object contact is
resolved by PhysX. This is a development oracle, not a collision-free guarantee.
"""

import sys
import types

import numpy as np


def install():
    if getattr(sys.modules.get("envs.robot.planner"), "_xsteer_semantic", False):
        return
    if "envs.robot.robot" in sys.modules:
        raise RuntimeError("Select the RoboTwin planner before importing upstream robot modules")

    class JointTrajectory:
        """Time-parameterize policy qpos actions without loading a planning world."""

        def __init__(self, dof):
            self.joint_vel_limits = np.ones(dof)
            self.joint_acc_limits = np.ones(dof)

        def TOPP(self, path, step, verbose=False):
            from mplib import Planner as MplibPlanner

            return MplibPlanner.TOPP(self, path, step, verbose=verbose)

        def plan_grippers(self, now_val, target_val):
            return dict(
                num_step=200,
                per_step=(target_val - now_val) / 200,
                result=np.linspace(now_val, target_val, 200),
            )

    class Planner(JointTrajectory):
        def __init__(self, urdf, srdf, group, origin, entity, *args, scene=None):
            import mplib

            self.planner = mplib.Planner(
                urdf=urdf,
                srdf=srdf,
                move_group=group,
                user_link_names=[link.name for link in entity.get_links()],
                user_joint_names=[j.name for j in entity.get_active_joints()],
                use_convex=False,
            )
            self.planner.set_base_pose(mplib.Pose(origin.p, origin.q))
            # The upstream SRDF comments out rear-arm adjacency exclusions even
            # though those fixed links remain in the full URDF. Exclude direct
            # parent/child joints, as in standard SRDF collision conventions.
            import xml.etree.ElementTree as ET

            acm = self.planner.planning_world.get_allowed_collision_matrix()
            for joint in ET.parse(urdf).getroot().findall("joint"):
                acm.set_entry(
                    joint.find("parent").attrib["link"], joint.find("child").attrib["link"], True
                )
            self.TOPP = self.planner.TOPP
            # Use the actual tabletop. The dustbin mother shifts the table
            # +0.3 m in X; a fixed box at the origin invents collisions there.
            import sapien
            from mplib.collision_detection import fcl

            table_entity = next(e for e in scene.get_entities() if e.name == "table")
            shapes = [
                shape
                for body in table_entity.components
                if isinstance(body, sapien.physx.PhysxRigidBaseComponent)
                for shape in body.collision_shapes
                if isinstance(shape, sapien.physx.PhysxCollisionShapeBox)
            ]
            top = max(shapes, key=lambda s: s.half_size[0] * s.half_size[1])
            pose = table_entity.get_pose() * top.local_pose
            table = fcl.CollisionObject(
                fcl.Box(2 * np.asarray(top.half_size)), mplib.Pose(pose.p, pose.q)
            )
            self.planner.planning_world.add_object("table", table)
            # Fingertips may touch the support when grasping flat objects. PhysX
            # still enforces those contacts; all other links avoid the tabletop.
            for name in ("fl_link7", "fl_link8", "fr_link7", "fr_link8"):
                acm.set_entry(name, "table", True)

        def plan_path(self, qpos, target, constraint_pose=None, arms_tag=None, **kw):
            import mplib

            goal = mplib.Pose(target.p, target.q)
            if constraint_pose is not None:
                if list(constraint_pose) != [1, 1, 1, 0, 0, 0]:
                    raise NotImplementedError("Unsupported partial-pose constraint")
                result = self.planner.plan_screw(goal, np.asarray(qpos), time_step=1 / 250)
                if result["status"] != "Success" and getattr(self, "motion_fallback", False):
                    # Motion oracles may route a grasp approach around scene guards.
                    # PhysX contact and task-specific swept constraints remain authoritative.
                    result = self.planner.plan_pose(
                        goal, np.asarray(qpos), time_step=1 / 250, planning_time=5
                    )
            else:
                result = self.planner.plan_screw(goal, np.asarray(qpos), time_step=1 / 250)
                if result["status"] != "Success":
                    result = self.planner.plan_pose(
                        goal, np.asarray(qpos), time_step=1 / 250, planning_time=5
                    )
            if result["status"] != "Success":
                print(
                    f"MPLib {arms_tag}: {result['status']} constraint={constraint_pose}", flush=True
                )
                if constraint_pose is not None:
                    print(
                        "COLLISIONS",
                        [
                            (c.link_name1, c.link_name2)
                            for c in self.planner.planning_world.check_collision()
                        ],
                        flush=True,
                    )
            return result

        def plan_batch(self, qpos, targets, **kw):
            results = []
            found = False
            for target in targets:
                result = {"status": "NotAttempted"} if found else self.plan_path(qpos, target, **kw)
                results.append(result)
                found |= result["status"] == "Success"
            return {
                "status": np.array([r["status"] for r in results]),
                "position": [r.get("position", []) for r in results],
                "velocity": [r.get("velocity", []) for r in results],
            }

    shim = types.ModuleType("envs.robot.planner")
    shim._xsteer_semantic = True
    shim.MplibPlanner = shim.CuroboPlanner = Planner
    sys.modules[shim.__name__] = shim
    from envs.robot.robot import Robot

    def set_planner(robot, scene=None):
        robot.communication_flag = False
        for arm in ("left", "right"):
            trajectory = JointTrajectory(len(getattr(robot, f"{arm}_arm_joints_name")))
            setattr(robot, f"{arm}_mplib_planner", trajectory)
            setattr(robot, f"{arm}_planner", trajectory)

    Robot.set_planner = set_planner

    def build_oracle_planners(robot, scene):
        robot.communication_flag = False
        for arm in ("left", "right"):
            planner = Planner(
                *[
                    getattr(robot, f"{arm}_{key}")
                    for key in (
                        "urdf_path",
                        "srdf_path",
                        "move_group",
                        "entity_origion_pose",
                        "entity",
                    )
                ],
                scene=scene,
            )
            setattr(robot, f"{arm}_planner", planner)
            setattr(robot, f"{arm}_mplib_planner", planner)

    shim.build_oracle_planners = build_oracle_planners
    shim.build_native_ee_planners = build_native_ee_planners


# RoboTwin's own CuroboPlanner per (arm, config, base pose), shared by the episodes of a
# process: building one loads cuRobo and warms it up, which takes seconds.
_NATIVE_EE_PLANNERS = {}


def _native_planner_module():
    """The upstream envs/robot/planner.py, loaded beside the shim that replaces it."""
    name = "_xsteer_robotwin_native_planner"
    if name in sys.modules:
        return sys.modules[name]
    import importlib.util
    import os

    import warp as wp

    if not hasattr(wp, "torch"):
        # cuRobo v0.7.8 calls wp.torch.device_from_torch; newer Warp has it at top level
        # (the same alias upstream OpenWAM's RoboTwin evaluation installs).
        wp.torch = types.SimpleNamespace(
            **{
                key: getattr(wp, key)
                for key in (
                    "from_torch",
                    "to_torch",
                    "device_from_torch",
                    "device_to_torch",
                    "dtype_from_torch",
                    "dtype_to_torch",
                    "stream_from_torch",
                    "stream_to_torch",
                )
                if hasattr(wp, key)
            }
        )
    # Upstream swallows a failed cuRobo import; import it here so the error surfaces.
    import envs._GLOBAL_CONFIGS as CONFIGS
    from curobo.wrap.reacher.motion_gen import MotionGen  # noqa: F401

    path = os.path.join(CONFIGS.ROOT_PATH, "envs/robot/planner.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "CuroboPlanner"):
        raise RuntimeError(f"{path} defined no CuroboPlanner (cuRobo import failed)")
    return module


def build_native_ee_planners(robot):
    """Give the robot RoboTwin's own cuRobo planners, as Robot.set_planner does upstream.

    Native take_action('ee') plans each arm through robot.<arm>_plan_path, which calls
    robot.<arm>_planner. qpos actions keep the joint-trajectory stub (<arm>_mplib_planner).
    """
    import fcntl
    import os
    import tempfile

    import envs._GLOBAL_CONFIGS as CONFIGS

    native = _native_planner_module()
    left = os.path.join(CONFIGS.ROOT_PATH, robot.left_curobo_yml_path)
    right = os.path.join(CONFIGS.ROOT_PATH, robot.right_curobo_yml_path)
    if left != right:
        raise NotImplementedError("Different arm embodiments need upstream's planner processes")
    robot.communication_flag = False
    for arm in ("left", "right"):
        yml = left.replace("curobo.yml", f"curobo_{arm}.yml") if robot.is_dual_arm else left
        origin = getattr(robot, f"{arm}_entity_origion_pose")
        key = (arm, yml, tuple(np.round(origin.p, 6)), tuple(np.round(origin.q, 6)))
        if key not in _NATIVE_EE_PLANNERS:
            # Warmup JIT-compiles Warp kernels into a cache shared by the node's processes;
            # concurrent compiles delete each other's files, so build one planner at a time.
            with open(os.path.join(tempfile.gettempdir(), "xsteer_curobo_build.lock"), "w") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                _NATIVE_EE_PLANNERS[key] = native.CuroboPlanner(
                    origin,
                    getattr(robot, f"{arm}_arm_joints_name"),
                    [j.get_name() for j in getattr(robot, f"{arm}_entity").get_active_joints()],
                    yml_path=yml,
                )
        setattr(robot, f"{arm}_planner", _NATIVE_EE_PLANNERS[key])
    robot._xsteer_native_ee = True
