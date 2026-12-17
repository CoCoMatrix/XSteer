"""CPU checks of scene edits and task-specific history; not physical-success tests."""

from copy import deepcopy

import numpy as np
import pytest

from platforms.robodojo.tasks import SOLVERS, TASKS
from platforms.robodojo.tasks._motion_control import box_detour
from platforms.robodojo.tasks._motion_scene import AddedBox, author_box, raised_layout
from platforms.robodojo.tasks.deposit_coin_motion import segment_intersects_box
from platforms.robodojo.tasks.push_T_motion import t_push_contact
from platforms.robodojo.tasks.put_bottles_into_dustbin_motion import GraspHistory, grasp_half
from platforms.robodojo.tools.compare_motion_scenes import compare
from platforms.robodojo.variants.instruct.motion import build, make_motion_entries


def test_height_edits_only_requested_z_and_does_not_mutate_source():
    source = {
        "Rigid": {
            "mug": [
                {
                    "label": "mug0",
                    "default_pos": [1.0, 2.0, 3.0],
                    "default_ori": [0.5, 0.5, 0.5, 0.5],
                    "physics": {"mass": 0.25, "friction": 0.38},
                },
                {"label": "mug1", "default_pos": [4.0, 5.0, 6.0]},
            ]
        },
        "Table": {"height": 0.765},
        "Geometry": {"rack": [{"color": "native"}]},
    }
    original = deepcopy(source)
    changed = raised_layout(source, ("mug0",), 0.035)
    assert source == original
    assert changed["Rigid"]["mug"][0]["default_pos"][2] == pytest.approx(3.035)
    changed["Rigid"]["mug"][0]["default_pos"][2] = 3.0
    assert changed == source
    with pytest.raises(ValueError, match="Unknown pedestal"):
        raised_layout(source, ("missing",), 0.03)


def test_added_geometry_is_static_and_idempotent():
    pytest.importorskip("pxr", reason="needs the Isaac Sim USD runtime")
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    box = AddedBox("pedestal", (0.0, 0.0, 0.785), (0.12, 0.12, 0.04), "pedestal")
    for _ in range(2):
        prim = author_box(stage, "/World", box)
    assert prim.HasAPI(UsdPhysics.CollisionAPI)
    assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
    assert len(UsdGeom.Xformable(prim).GetOrderedXformOps()) == 2
    assert len([p for p in stage.Traverse() if p.GetName() == "pedestal"]) == 1


def test_detour_changes_a_blocked_path_and_clears_inflated_geometry():
    start, goal = np.array([-0.2, 0.0, 0.9]), np.array([0.2, 0.0, 0.9])
    lo, hi, radius = np.array([-0.02, -0.04, 0.765]), np.array([0.02, 0.04, 1.0]), 0.03
    assert segment_intersects_box(start, goal, lo - radius, hi + radius)
    path = [start, *box_detour(start, goal, lo, hi, radius)]
    assert len(path) > 2
    assert all(
        not segment_intersects_box(a, b, lo - radius, hi + radius)
        for a, b in zip(path[:-1], path[1:], strict=True)
    )
    clear_start, clear_goal = start + [0, -0.2, 0], goal + [0, -0.2, 0]
    assert len(box_detour(clear_start, clear_goal, lo, hi, radius)) == 1


def test_t_contact_accounts_for_empty_notch_in_bounding_box():
    assert t_push_contact([0, 1]) == pytest.approx([-0.005, -0.01])
    assert t_push_contact([1, 0]) == pytest.approx([-0.04, 0])
    assert t_push_contact([-1, 0]) == pytest.approx([0.04, 0])


def test_grasp_history_requires_sustained_evidence_and_latches_first_pickup():
    history = GraspHistory(["bottle"], 3)
    upper = {"bottle": ("right", [0.0, 0.0, 0.04], 0.70)}
    lower = {"bottle": ("left", [0.0, 0.0, -0.04], 0.25)}
    history.update(upper)
    history.update({})
    history.update(upper)
    history.update(upper)
    assert not history.matches("upper")
    history.update(upper)
    for _ in range(4):
        history.update(lower)
    assert history.matches("upper")
    assert not history.matches("lower")
    restored = GraspHistory(["bottle"], 3)
    restored.restore(history.snapshot())
    assert restored.matches("upper") and not restored.matches("lower")
    assert grasp_half(0.5) is None


def test_bottle_pair_has_same_scene_and_disjoint_goal():
    entries = make_motion_entries()
    pair = [e for e in entries if e.base_task == "put_bottles_into_dustbin"]
    assert len(pair) == 2
    kwargs = [dict(e.task_kwargs) for e in pair]
    assert {k.pop("grasp_half") for k in kwargs} == {"upper", "lower"}
    assert kwargs[0] == kwargs[1]
    assert pair[0].counterfactual_group == pair[1].counterfactual_group
    assert pair[0].seeds == pair[1].seeds  # one scene per seed, two instructions
    assert len(build()) == 9  # Eight task IDs, two bottle prompts.
    for entry in entries:
        assert TASKS[entry.task] == entry.base_task
        assert entry.task in SOLVERS
        assert entry.seeds[0] == 0 and len(entry.seeds) == len(set(entry.seeds)) == 25
        if entry.base_task != "put_bottles_into_dustbin":
            assert entry.counterfactual_group is None


def test_scene_audit_accepts_height_only_and_rejects_physics_or_xy_changes():
    native = {
        "native_task_name": "hang_mugs",
        "configs": {"eval_cfg": {"task_name": "hang_mugs"}},
        "generated_scene": {"label": "mug0", "default_pos": [0.0, 0.0, 0.8], "friction": 0.4},
        "object_pose": {"mug0": [0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0]},
        "ee_pose": {},
        "cameras": {},
        "joint_positions_and_grippers": [],
    }
    variant = deepcopy(native)
    variant["native_task_name"] = "hang_mugs_motion"
    variant["configs"]["eval_cfg"]["task_name"] = "hang_mugs_motion"
    variant["generated_scene"]["default_pos"][2] += 0.025
    variant["object_pose"]["mug0"][2] += 0.025
    entry = {
        "base_task": "hang_mugs",
        "task": "hang_mugs_motion",
        "task_kwargs": {"pedestal_height": 0.025},
    }
    boxes = [{"role": "pedestal", "static_collider": True}] * 3
    assert compare(native, variant, entry, boxes)["passed"]
    assert not compare(native, variant, entry, [{"role": "pedestal"}] * 3)["passed"]
    variant["generated_scene"]["friction"] = 0.8
    assert not compare(native, variant, entry, boxes)["passed"]
    variant["generated_scene"]["friction"] = 0.4
    variant["object_pose"]["mug0"][0] += 0.01
    assert not compare(native, variant, entry, boxes)["passed"]
