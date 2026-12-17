from pathlib import Path

import pytest
from pydantic import ValidationError

from xsteer.schema import (
    CanvasSlot,
    LeakageError,
    S1Capabilities,
    SteerCommand,
    TextLevel,
    TextSlot,
    assert_no_leakage,
    load_suite,
)

EXAMPLE = Path(__file__).resolve().parents[1] / "suites" / "_example" / "example.json"


def test_example_suite_is_valid():
    suite = load_suite(EXAMPLE)
    assert len(suite.entries) == 7
    assert "ArrangeBreadBasket" in suite.heldout_tasks()


def test_leakage_check():
    suite = load_suite(EXAMPLE)
    assert_no_leakage(["PickPlaceCounterToCabinet"], suite)
    with pytest.raises(LeakageError):
        assert_no_leakage(["PickPlaceCounterToCabinet", "ArrangeBreadBasket"], suite)
    assert_no_leakage(["PickPlaceCounterToCabinet"], {"ArrangeBreadBasket"})
    with pytest.raises(LeakageError):
        assert_no_leakage(["ArrangeBreadBasket"], {"ArrangeBreadBasket"})


def _entry(**overrides):
    base = load_suite(EXAMPLE).entries[1].model_dump()
    base.update(overrides)
    return base


def test_steering_split_must_name_its_factor():
    from xsteer.schema import SuiteEntry

    with pytest.raises(ValidationError):
        SuiteEntry.model_validate(_entry(factor=None))


def test_split_must_match_track():
    from xsteer.schema import SuiteEntry

    with pytest.raises(ValidationError):
        SuiteEntry.model_validate(_entry(track="iterate"))


def test_command_needs_a_slot():
    with pytest.raises(ValidationError):
        SteerCommand(t=0, trigger="start")


def test_canvas_accepts_g1_marks_and_rejects_what_g1_never_draws():
    nine = [(i / 10, 0.5) for i in range(9)]
    full = CanvasSlot(camera="c", box=(0.1, 0.2, 0.3, 0.4), point=(0.9, 0.9), trace=[nine])
    assert len(full.trace[0]) == 9
    for bad in (
        {"trace": [*nine, (0.95, 0.5)]},
        {"trace": [(0.1, 0.1)]},
        {"point": (1.2, 0.5)},
        {"box": (0.5, 0.5, 0.2, 0.9)},
        {},
        {"points": [{"kind": "grasp", "uv": [1, 2], "arm": "left"}], "polylines": [], "boxes": []},
    ):
        with pytest.raises(ValidationError):
            CanvasSlot.model_validate({"camera": "c", **bad})


def test_capabilities_reject_undeclared_slots():
    caps = S1Capabilities(accepts={"text"}, text_levels={TextLevel.SUBTASK})
    text_only = SteerCommand(t=0, trigger="start", text=TextSlot(level="subtask", content="x"))
    caps.check(text_only)
    with_canvas = SteerCommand(
        t=0,
        trigger="start",
        text=TextSlot(level="subtask", content="x"),
        canvas=CanvasSlot(camera="cam", point=(0.1, 0.2)),
    )
    with pytest.raises(ValueError):
        caps.check(with_canvas)


def test_arm_literal_matches_conventions():
    from typing import get_args

    from xsteer.conventions import ARMS
    from xsteer.schema import Arm

    assert get_args(Arm) == ARMS


def test_schema_imports_without_pillow():
    import subprocess
    import sys

    modules = "xsteer.schema, xsteer.primitives, xsteer.suite_builder"
    code = f"import sys; sys.modules['PIL'] = None; import {modules}"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True).returncode == 0
