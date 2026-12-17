import hashlib
import re
from collections import Counter

import numpy as np

from platforms.libero.tasks.instruct_catalog import CANDIDATES, HERE, LAYOUTS
from platforms.libero.tasks.instruct_env import ReviewedTask
from platforms.libero.variants.instruct._candidates import ACCEPTED, CONDITIONS
from xsteer.suite_builder import build_suite


def test_suite_keeps_the_reviewed_scenes_and_instructions():
    suite = build_suite("libero", "dev")
    entries = [entry for entry in suite.entries if entry.task in CANDIDATES]
    assert Counter(e.split.value for e in entries) == {
        "semantic": 14,
        "spatial": 12,
        "rebind": 7,
        "composition": 12,
        "motion": 6,
    }
    assert {e.task for e in entries} == ACCEPTED
    assert all(e.acceptance == "accepted" for e in entries)
    assert {e.task_kwargs["condition"] for e in entries if e.task in CONDITIONS} == {
        key for keys in CONDITIONS.values() for key in keys
    }
    assert CANDIDATES.keys() == LAYOUTS["scenes"].keys()
    for entry in entries:
        scene = CANDIDATES[entry.task]
        layout = LAYOUTS["scenes"][entry.task]
        condition = scene["conditions"][entry.task_kwargs["condition"]]
        assert condition["instruction"] == entry.instruction
        bddl = (HERE / "instruct_scenes" / (entry.task + ".bddl")).read_bytes()
        source_domain = next(
            domain
            for domain in (
                "LIBERO_Floor_Manipulation",
                "LIBERO_Tabletop_Manipulation",
                "LIBERO_Kitchen_Tabletop_Manipulation",
                "LIBERO_Living_Room_Tabletop_Manipulation",
                "LIBERO_Study_Tabletop_Manipulation",
            )
            if domain.lower() == layout["domain"]
        )
        restored, count = re.subn(
            rb"\(problem " + entry.task.encode() + rb"\)",
            b"(problem " + source_domain.encode() + b")",
            bddl,
        )
        assert count == 1 and hashlib.sha256(restored).hexdigest() == scene["scene_sha256"]
        if guard := layout.get("guard"):
            poses = np.asarray(guard["poses"])
            assert poses.shape == (50, 7)
            np.testing.assert_allclose(np.linalg.norm(poses[:, 3:], axis=1), 1)
            assert all(size > 0 for size in guard["half_size"])
            assert all(
                set(entry.seeds).isdisjoint(bad) for bad in guard.get("diagnostics", {}).values()
            )


def test_replaced_objects_have_patches_for_the_full_native_bank():
    patch_dir = HERE / "instruct_states"
    expected = {name for name, layout in LAYOUTS["scenes"].items() if layout.get("mapped_state")}
    assert {p.stem for p in patch_dir.glob("*.npz")} == expected
    for name in expected:
        with np.load(patch_dir / (name + ".npz"), allow_pickle=False) as patch:
            columns = patch["columns"]
            assert len(columns) and np.all(np.diff(columns) > 0)
            assert patch["values"].shape == (50, len(columns))
            assert np.isfinite(patch["values"]).all()


def test_order_depends_on_first_physical_events_including_after_restore():
    class Native:
        def _check_success(self):
            return True

    class Probe(ReviewedTask, Native):
        def goal_holds(self, tokens):
            return tokens[0] in self.live

    probe = Probe()
    probe.condition = {"goals": [["A"], ["B"]], "forbidden": [["C"]], "ordered": True}
    probe.goals = {x.lower(): [x] for x in "ABC"}
    probe.first, probe.truth, probe.clock = {}, {}, 0

    def observe(*live):
        probe.live = live
        probe.observe_goals()

    observe()
    initial = probe.history()
    observe("A", "B")
    assert not probe._check_success()
    probe.restore_history(initial)
    observe("B")
    observe("A", "B")
    assert not probe._check_success()
    probe.restore_history(initial)
    observe("A")
    observe("A", "B")
    assert probe._check_success()
    observe("C")
    observe("A", "B")
    assert not probe._check_success()
