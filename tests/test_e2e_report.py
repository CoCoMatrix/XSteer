import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "e2e_report", Path(__file__).resolve().parents[1] / "scripts" / "e2e_report.py"
)
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def summary(first_parts=(), steps=None, first=1):
    return {
        "has_obstacles": True,
        "first_command": first if steps else None,
        "first_parts": list(first_parts),
        "steps_by_part": steps or {},
    }


def test_obstacle_kind():
    assert report.obstacle_kind(None) is None
    assert report.obstacle_kind({"has_obstacles": False}) is None
    assert report.obstacle_kind(summary()) == "clear"
    assert report.obstacle_kind(summary(["arm"], {"arm": 4})) == "arm only"
    assert report.obstacle_kind(summary(["gripper"], {"gripper": 3, "arm": 9})) == "gripper"
    assert report.obstacle_kind(summary(["object"], {"object": 2})) == "gripper"
    assert report.obstacle_kind(summary(["arm"], {"arm": 4, "gripper": 1})) == "arm first"
