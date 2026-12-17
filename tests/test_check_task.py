import json
import sys
from collections import deque
from types import ModuleType

import numpy as np
import pytest

from xsteer.check_task import main
from xsteer.platform import PlatformAdapter, PrivilegedState, ResetObject, workspace_supported
from xsteer.schema.suite import SuiteEntry


@pytest.fixture
def toy_platform(monkeypatch, tmp_path):
    pytest.importorskip("PIL")

    class ToyAdapter(PlatformAdapter):
        name = "toy"
        defect = None
        defect_entry = "right"
        defect_seeds = {14}
        resets = 0

        def reset(self, entry, seed):
            self.entry, self.seed = entry, seed
            self.resets += 1
            self.position = 0
            self.steps = 0
            self.fixture = np.zeros(1)
            if self.broken("fixture reset"):
                self.fixture[0] = self.resets
            if self.broken("reset"):
                self.position = self.resets % 2
            return {}

        def step(self, action):
            self.steps += 1
            self.position += int(action[0])
            return {}

        def noop_action(self):
            return np.array([1 if self.broken("noop") else 0])

        def frame(self):
            if self.broken("frame"):
                raise RuntimeError("camera unavailable")
            return np.full((20, 20, 3), 128 + 30 * self.position, dtype=np.uint8)

        def privileged_state(self):
            pose = np.array([self.position, 0, 0, 1, 0, 0, 0])
            return PrivilegedState(0, {}, {}, {}, {"object": pose})

        def check_success(self, entry):
            assert entry is self.entry
            target = entry.task_kwargs["target"]
            success = self.position == target
            if self.broken("trivial"):
                success = True
            if self.broken("success window"):
                success = self.steps >= self.trivial_after
            if self.broken("indistinguishable"):
                success = abs(self.position) == abs(target)
            return {"success": success, "rubric": {}}

        def reset_objects(self):
            return {
                "object": ResetObject(
                    not self.broken("unsupported"), 0.5 if self.broken("moving") else 0, 0
                )
            }

        def reset_issues(self):
            return ["object is outside its workspace"] if self.broken("scene") else []

        def is_official_task(self, entry):
            return entry.task == "MoveObject"

        def get_state(self):
            return {"physical": (self.position, deque([self.fixture], maxlen=1))}

        def set_state(self, state):
            if not self.broken("restore"):
                position, fixtures = state["physical"]
                self.position = position
                if not self.broken("partial restore"):
                    self.fixture[:] = fixtures[0]

        def broken(self, defect):
            return (
                self.defect == defect
                and self.entry.entry_id == self.defect_entry
                and self.seed in self.defect_seeds
            )

    def solve(adapter, entry):
        if not adapter.broken("unsolvable"):
            adapter.position = entry.task_kwargs["target"]
            adapter.fixture[:] = 1

    entries = [
        SuiteEntry(
            entry_id=name,
            platform="toy",
            track="instruct",
            split="spatial",
            base_task="MoveObject",
            task=f"Move{name.title()}",
            task_kwargs={"target": target},
            factor=name,
            seeds=list(range(10, 15)),
            instruction=f"Move the object {name}.",
            counterfactual_group="directions",
            reference_plan=[{"subtask": "move the object", "predicate": "at_target"}],
        )
        for name, target in (("left", -2), ("right", 2))
    ]
    entries.append(
        entries[0].model_copy(
            update={"entry_id": "official", "task": "MoveObject", "counterfactual_group": None}
        )
    )
    adapter = ModuleType("platforms.toy.adapter")
    ToyAdapter.__module__ = adapter.__name__
    adapter.ToyAdapter = ToyAdapter
    tasks = ModuleType("platforms.toy.tasks")
    tasks.SOLVERS = {"MoveLeft": solve, "MoveRight": solve, "MoveObject": solve}
    for module in (adapter, tasks):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr("xsteer.check_task.collect_entries", lambda platform: entries)
    monkeypatch.setenv("XSTEER_OUTPUT", str(tmp_path))
    return ToyAdapter, tmp_path / "check_task" / "toy"


@pytest.mark.parametrize("defect, solved", [(None, 5), ("unsolvable", 4)])
def test_good_tasks_write_a_summary_and_review_image(toy_platform, defect, solved):
    from PIL import Image

    adapter, output = toy_platform
    adapter.defect = defect
    assert main(["--platform", "toy"]) == 0
    report = json.loads((output / "summary.json").read_text())
    assert report["passed"]
    left, right, official = report["entries"]
    assert left["entry_id"] == "left" and left["solved_seeds"] == list(range(10, 15))
    assert right["entry_id"] == "right" and right["solved_seeds"] == list(range(10, 10 + solved))
    assert official["entry_id"] == "official" and official["solved_seeds"] == list(range(10, 15))
    with Image.open(output / "review.jpg") as image:
        assert image.format == "JPEG"
        # Decode a row for each entry. Both start at zero and end in opposite directions.
        for y, final in ((45, 68), (237, 188)):
            assert image.getpixel((375, y))[0] == pytest.approx(128, abs=3)
            assert image.getpixel((703, y))[0] == pytest.approx(final, abs=3)


@pytest.mark.parametrize(
    "defect, seeds, message",
    [
        ("reset", {14}, "right, seed 14 [builds] simulator states differ between resets"),
        ("fixture reset", {14}, "right, seed 14 [builds] simulator states differ between resets"),
        (
            "unsupported",
            {14},
            "right, seed 14 [reset validity] object has no support inside the workspace",
        ),
        ("moving", {14}, "right, seed 14 [reset validity] object is still moving (0.5 m/s"),
        ("scene", {14}, "right, seed 14 [reset validity] object is outside its workspace"),
        ("trivial", {14}, "right, seed 14 [not trivial] success is true at reset"),
        ("noop", {14}, "right, seed 14 [not trivial] success is true after 2 noop steps"),
        ("unsolvable", {13, 14}, "right, seed 13, seed 14 [solvable] 3/5 seeds solved"),
        ("indistinguishable", {14}, "right, seed 14 [distinguishable] left: peer also succeeds"),
        ("frame", {10}, "right, seed 10 [review image] camera unavailable"),
    ],
)
def test_seeded_defect_fails_with_context(toy_platform, defect, seeds, message, capsys):
    adapter, output = toy_platform
    adapter.defect = defect
    adapter.defect_seeds = seeds
    if defect == "indistinguishable":
        # Only the second source direction fails.
        adapter.defect_entry = "left"
    assert main(["--platform", "toy", "--noop-steps", "2"]) == 1
    assert message in capsys.readouterr().err
    assert not json.loads((output / "summary.json").read_text())["passed"]
    assert (output / "review.jpg").is_file()


def test_official_reset_issue_warns_and_still_runs_solver(toy_platform, capsys):
    adapter, output = toy_platform
    adapter.defect = "moving"
    adapter.defect_entry = "official"
    assert main(["--platform", "toy", "--entry", "official"]) == 0
    report = json.loads((output / "summary.json").read_text())
    (entry,) = report["entries"]
    assert report["passed"] and not entry["failures"]
    assert entry["solved_seeds"] == list(range(10, 15))
    assert len(entry["warnings"]) == 1
    (warning,) = entry["warnings"]
    assert "official, seed 14 [reset validity] object is still moving" in warning
    assert f"warning: {warning}" in capsys.readouterr().err


def test_official_trivial_reset_still_fails(toy_platform, capsys):
    adapter, _ = toy_platform
    adapter.defect = "trivial"
    adapter.defect_entry = "official"
    assert main(["--platform", "toy", "--entry", "official"]) == 1
    assert "official, seed 14 [not trivial] success is true at reset" in capsys.readouterr().err


def test_explicit_entry_seed_limit_and_output(toy_platform, tmp_path, capsys):
    adapter, _ = toy_platform
    adapter.defect = "indistinguishable"
    adapter.defect_entry = "left"
    adapter.defect_seeds = {10}
    output = tmp_path / "chosen"
    args = ["--platform", "toy", "--entry", "right", "--seeds", "1", "--output", str(output)]
    assert main(args) == 1
    assert "right, seed 10 [distinguishable] left" in capsys.readouterr().err
    (entry,) = json.loads((output / "summary.json").read_text())["entries"]
    assert entry["entry_id"] == "right" and entry["seeds"] == [10]


@pytest.mark.parametrize("defect", ["restore", "partial restore"])
def test_counterfactual_requires_a_complete_restore(toy_platform, defect, capsys):
    adapter, _ = toy_platform
    adapter.defect = defect
    assert main(["--platform", "toy"]) == 1
    assert "left, seed 14 [distinguishable] right: simulator state was not restored" in (
        capsys.readouterr().err
    )


@pytest.mark.parametrize("samples_per_step", [1, 3])
def test_nontrivial_fills_the_success_window(toy_platform, capsys, samples_per_step):
    adapter, _ = toy_platform
    adapter.defect = "success window"
    adapter.success_window_steps = 10
    adapter.trivial_after = (10 + samples_per_step - 1) // samples_per_step
    adapter.success_window_elapsed = lambda self, steps: steps * samples_per_step >= 10
    assert main(["--platform", "toy", "--noop-steps", "2"]) == 1
    assert (
        f"right, seed 14 [not trivial] success is true after {adapter.trivial_after} noop steps"
        in (capsys.readouterr().err)
    )


def test_workspace_support_requires_a_chain_to_the_counter():
    contacts = {("mug", "tray"), ("tray", "counter"), ("bottle", "floor"), ("lid", "bottle")}
    assert workspace_supported(contacts, {"counter"}) == {"counter", "tray", "mug"}
