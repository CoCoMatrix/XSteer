"""Measured native-skill carry paths for co-located Composition fixtures."""

import json

import numpy as np
import transforms3d as t3d

from .geometry import bounds


def checked_grasp(c, actor, arm, pre_dis=0.08, grasp_dis=0.0, contact_ids=None):
    """Validate native TCP candidates using the same end-link transform as execution."""
    from envs.utils import Action

    wrapper = getattr(c.robot, str(arm) + "_planner")
    qpos = getattr(c.robot, str(arm) + "_entity").get_qpos()

    def reachable(pre, grasp):
        if pre is None or grasp is None:
            return False
        q = qpos.copy()
        for index, pose in enumerate((pre, grasp)):
            target = c.robot._trans_from_gripper_to_endlink(pose, arm_tag=str(arm))
            result = wrapper.plan_path(
                q, target, constraint_pose=[1, 1, 1, 0, 0, 0] if index else None
            )
            if result["status"] != "Success":
                return False
            q[wrapper.planner.move_group_joint_indices] = result["position"][-1]
        return True

    def actions(pre, grasp):
        return arm, [
            Action(arm, "move", target_pose=list(pre)),
            Action(arm, "move", target_pose=list(grasp), constraint_pose=[1, 1, 1, 0, 0, 0]),
            Action(arm, "close", target_gripper_pos=0.0),
        ]

    pre, grasp = c.choose_grasp_pose(
        actor, arm, pre_dis=pre_dis, target_dis=grasp_dis, contact_point_id=contact_ids
    )
    if reachable(pre, grasp):
        return actions(pre, grasp)
    ids = contact_ids if contact_ids is not None else [i for i, _ in actor.iter_contact_points()]
    if isinstance(ids, int):
        ids = [ids]
    for point_id in ids:
        contact = actor.get_contact_point(point_id, "matrix")
        rotation = contact[:3, :3] @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
        origin = np.r_[
            contact[:3, 3] - (0.12 + pre_dis) * rotation[:, 0],
            t3d.quaternions.mat2quat(rotation),
        ]
        for pre in c.robot.create_target_pose_list(origin, actor.get_contact_point(point_id), arm):
            grasp = np.asarray(pre).copy()
            grasp[:3] += (pre_dis - grasp_dis) * t3d.quaternions.quat2mat(grasp[3:])[:, 0]
            if reachable(pre, grasp):
                return actions(pre, grasp)
    raise RuntimeError("No reachable pre-grasp and grasp pose for the selected contacts")


def switch_oracle(c):
    from envs.utils import ArmTag

    c.mother.play_once(c)
    direction = -c.switch.get_pose().to_transformation_matrix()[:3, 0]
    arm = ArmTag("right" if direction[0] > 0 else "left")
    for attempt in range(5):
        for _ in range(125):
            c.scene.step()
        print(
            json.dumps(
                dict(event="switch_press", attempt=attempt, qpos=c.switch.get_qpos().tolist())
            ),
            flush=True,
        )
        if c.mother.check_success(c):
            break
        if attempt < 4:
            c.move(c.move_by_displacement(arm, z=-0.005, move_axis="arm"))


def drawer_oracle(component):
    c = component
    arm = c.arm_tag

    def trace(label):
        row = dict(
            event="drawer_carry",
            label=label,
            step=c.evidence.steps,
            payload=c.subject.get_pose().p.tolist(),
            held=sorted(c.evidence.currently_held[0]),
            drawer=c.cabinet.get_qpos().tolist(),
            wrist=c.get_arm_pose(arm),
        )
        c.evidence.events.append(row)
        print(json.dumps(row), flush=True)

    c.origin_z = c.subject.get_pose().p[2]
    c.move(c.checked_grasp(c.subject, arm, pre_dis=0.08, contact_ids=[0, 1, 2, 3]))
    trace("grasped")
    c.move(c.move_by_displacement(arm, z=0.10))
    trace("lifted")
    # Reorient in front of the cabinet, clear of its side wall. This moves the
    # held payload continuously; the original source pose remains on the table.
    point = c.subject.get_pose().p.copy()
    point[1] = -0.27
    c.move_subject(arm, point)
    pose = np.asarray(c.get_arm_pose(arm))
    rotation = t3d.axangles.axangle2mat([0, 1, 0], -np.pi / 3 if c.variant == "left" else np.pi / 3)
    center = c.subject.get_pose().p
    pose[:3] = center + rotation @ (pose[:3] - center)
    pose[3:] = t3d.quaternions.mat2quat(rotation @ t3d.quaternions.quat2mat(pose[3:]))
    c.move(c.move_to_pose(arm, pose))
    trace("reoriented")
    c.move(c.grasp_actor(c.cabinet, arm_tag=arm.opposite, pre_grasp_dis=0.05))
    for _ in range(4):
        c.move(c.move_by_displacement(arm.opposite, y=-0.04))
    trace("drawer_opened")
    drawer = c.cabinet.link_dict["link_1"].get_pose().to_transformation_matrix()
    top = (drawer @ [0, -0.097761, 0, 1])[2]
    point = c.subject.get_pose().p.copy()
    point[2] = top + 0.025 + (point[2] - bounds(c.subject)[0][2])
    c.move_subject(arm, point)
    target = np.asarray(c.cabinet.get_functional_point(0))[:3]
    point[:2] = target[:2]
    # Put the payload on the far side of the opening from the carrying wrist,
    # leaving the bulky gripper inside the rim while it descends.
    point[0] += 0.025 if c.variant == "left" else -0.025
    c.move_subject(arm, point)
    floor = (drawer @ [0, -0.198679, 0, 1])[2]
    point[2] = floor + 0.003 + (c.subject.get_pose().p[2] - bounds(c.subject)[0][2])
    c.move_subject(arm, point)
    trace("placed_before_release")
    c.move(c.open_gripper(arm))
    c.move(c.move_by_displacement(arm, z=0.08, move_axis="arm"))
    c.move(c.open_gripper(arm.opposite))
    c.evidence.events.append(
        dict(
            event="drawer_placement",
            stage=0,
            step=c.evidence.steps,
            qpos=c.cabinet.get_qpos().tolist(),
            payload=c.subject.get_pose().p.tolist(),
            target=target.tolist(),
        )
    )
