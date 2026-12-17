"""Finite IK and collision audit of the arm-selection candidates.

This tests the native contact orientations from both arms. A collision-free
endpoint is not proof of a complete solution; a finite failed search is not
proof of global impossibility. Actual positive and negative rollouts remain
necessary.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import transforms3d as t3d

from platforms.robotwin.adapter import RoboTwinAdapter
from platforms.robotwin.variants.instruct.motion import build


def audit(entry_id, seed, separator_sweep=False):
    import mplib

    adapter = RoboTwinAdapter()
    entry = next(e for e in build() if e.entry_id == entry_id)
    rows = []
    try:
        adapter.reset(entry, seed)
        env = adapter.env
        from envs.robot.planner import build_oracle_planners
        from envs.utils import ArmTag

        with adapter.runtime():
            mplib.set_global_seed(seed)
            build_oracle_planners(env.robot, env.scene)
            point_ids = [4, 5, 6, 7] if entry.base_task == "stamp_seal" else [0]
            # First retain all sampled IK solutions without the added guard.
            for arm in ("left", "right"):
                tag = ArmTag(arm)
                planner = getattr(env.robot, arm + "_planner").planner
                qpos = getattr(env.robot, arm + "_entity").get_qpos().copy()
                if entry.base_task == "turn_switch":
                    qpos[
                        [i for i in range(len(qpos)) if i not in planner.move_group_joint_indices]
                    ] = 0
                for point_id in point_ids:
                    contact = env.subject.get_contact_point(point_id, "matrix")
                    rotation = contact[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
                    origin = np.r_[
                        contact[:3, 3] - 0.12 * rotation[:, 0], t3d.quaternions.mat2quat(rotation)
                    ]
                    poses = env.robot.create_target_pose_list(
                        origin, env.subject.get_contact_point(point_id), tag
                    )
                    for index, pose in enumerate(poses):
                        goal = planner._transform_goal_to_wrt_base(mplib.Pose(pose[:3], pose[3:]))
                        # Sample only the selected arm: unrelated joints in the
                        # complete upstream URDF must remain at their reset pose.
                        mask = np.ones(len(qpos), dtype=bool)
                        mask[planner.move_group_joint_indices] = False
                        status, solutions = planner.IK(goal, qpos, mask=mask, n_init_qpos=40)
                        rows.append(
                            dict(
                                arm=arm,
                                contact=point_id,
                                orientation=index,
                                pose=list(pose),
                                open_status=status,
                                solutions=[]
                                if solutions is None
                                else [q.tolist() for q in solutions],
                            )
                        )
            env.configure_oracle()
            for row in rows:
                planner = getattr(env.robot, row["arm"] + "_planner").planner
                row["guard_collisions"] = []
                for qpos in row["solutions"]:
                    planner.robot.set_qpos(np.asarray(qpos), True)
                    collisions = planner.planning_world.check_collision()
                    row["guard_collisions"].append(
                        [
                            dict(
                                objects=[c.object_name1, c.object_name2],
                                links=[c.link_name1, c.link_name2],
                            )
                            for c in collisions
                        ]
                    )
            summary = {}
            for arm in ("left", "right"):
                arm_rows = [r for r in rows if r["arm"] == arm]
                summary[arm] = dict(
                    endpoint_poses=len(arm_rows),
                    open_ik_poses=sum(bool(r["solutions"]) for r in arm_rows),
                    guard_clear_poses=sum(
                        any(not c for c in r["guard_collisions"]) for r in arm_rows
                    ),
                    sampled_configurations=sum(len(r["solutions"]) for r in arm_rows),
                )
            sweep = []
            if entry.base_task == "stamp_seal" and separator_sweep:
                from mplib.collision_detection import fcl

                env.plan_direct_carry()
                side = -1 if env.variant == "right" else 1
                for distance in (0.20, 0.21, 0.22, 0.23, 0.235, 0.24, 0.245):
                    counts = {}
                    for arm in ("left", "right"):
                        planner = getattr(env.robot, arm + "_planner").planner
                        world = planner.planning_world
                        world.add_object(
                            "audit_guard",
                            fcl.CollisionObject(
                                fcl.Box([0.03, 1.4, 1.065]),
                                mplib.Pose([side * distance, 0.05, 1.2675], [1, 0, 0, 0]),
                            ),
                        )
                        qpos = getattr(env.robot, arm + "_entity").get_qpos()
                        world.set_qpos_all(qpos[planner.move_group_joint_indices])
                        initial_collisions = [
                            dict(
                                objects=[c.object_name1, c.object_name2],
                                links=[c.link_name1, c.link_name2],
                            )
                            for c in world.check_collision()
                        ]
                        clear = 0
                        for row in (r for r in rows if r["arm"] == arm):
                            for qpos in row["solutions"]:
                                world.set_qpos_all(
                                    np.asarray(qpos)[planner.move_group_joint_indices]
                                )
                                clear += not world.check_collision()
                        counts[arm] = dict(
                            initial_clear=not initial_collisions,
                            initial_collisions=initial_collisions,
                            clear_configurations=clear,
                        )
                        world.remove_object("audit_guard")
                    sweep.append(dict(distance=distance, arms=counts))
            return dict(
                entry_id=entry_id,
                seed=seed,
                designated_arm=env.variant,
                summary=summary,
                samples=rows,
                separator_sweep=sweep,
                scope=(
                    "Finite native-contact endpoint audit; not a proof of global "
                    "impossibility or full-path feasibility"
                ),
            )
    finally:
        adapter.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--entry",
        required=True,
        choices=[f"RT-MOT-{n:03}{suffix}" for n in (5, 6) for suffix in ("", "-mirror")],
    )
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--separator-sweep",
        action="store_true",
        help="Also test exploratory full-height separator positions",
    )
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    sources = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), *Path(__file__).parent.glob("motion*.py")]
    }
    report = audit(args.entry, args.seed, args.separator_sweep)
    report["source_files"] = sources
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
