"""Formal evaluation (frozen suites): eval seeds, step limits, entry selection, reporting."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from xsteer.evaluate import (
    _suite_entries_for_hash,
    episode_config,
    episode_seeds,
    evaluated_entries,
    load_suite,
)
from xsteer.interface.policy_eval import EvalConfig
from xsteer.report import render, tables
from xsteer.schema.suite import Split, SuiteEntry
from xsteer.suite_builder import build_suite, collect_entries, primary_entry_ids

ROOT = Path(__file__).resolve().parents[1]

# The latest frozen version is what platforms/<p>/protocol.py produces today; older frozen
# versions stay as committed.
LATEST = "v1.0"

# platform -> (evaluated entries, episodes per entry) in LATEST
PROTOCOL = {
    "libero": (30, 25),
    "robocasa365": (26, 25),
    "robocasa_gr1": (36, 10),
    "robotwin": (30, 25),
    "robodojo": (27, 25),
}


def _entry(**update):
    base = {
        "entry_id": "e",
        "platform": "p",
        "track": "instruct",
        "split": "spatial",
        "base_task": "t",
        "task": "t",
        "factor": "f",
        "seeds": [0, 1],
        "reference_plan": [{"subtask": "s", "predicate": "p"}],
    }
    base.update(update)
    return SuiteEntry.model_validate(base)


def test_eval_fields_are_validated():
    assert not _entry().evaluated
    assert _entry(eval_seeds=[5, 6], max_steps=10).evaluated
    with pytest.raises(ValueError, match="unique"):
        _entry(eval_seeds=[5, 5])
    with pytest.raises(ValueError, match="non-empty"):
        _entry(eval_seeds=[])
    with pytest.raises(ValueError, match="belongs to entries with eval_seeds"):
        _entry(max_steps=10)
    with pytest.raises(ValueError):
        _entry(eval_seeds=[1], max_steps=0)


def test_primary_entries_are_singles_and_first_group_members():
    entries = [
        _entry(entry_id="a1", counterfactual_group="g"),
        _entry(entry_id="b1", counterfactual_group="g"),
        _entry(entry_id="single"),
        _entry(entry_id="a2", counterfactual_group="h"),
        _entry(entry_id="b2", counterfactual_group="h"),
    ]
    assert primary_entry_ids(entries) == {"a1", "single", "a2"}


@pytest.fixture(scope="module", params=sorted(PROTOCOL))
def frozen(request):
    return request.param, build_suite(request.param, LATEST)


def test_protocol_counts(frozen):
    platform, suite = frozen
    n_entries, trials = PROTOCOL[platform]
    evaluated = [e for e in suite.entries if e.evaluated]
    assert len(evaluated) == n_entries
    assert {len(e.eval_seeds) for e in evaluated} == {trials}
    assert {e.entry_id for e in evaluated} == primary_entry_ids(suite.entries)
    assert all(e.acceptance.value == "accepted" for e in suite.entries)


def test_committed_v1_matches_the_protocol(frozen):
    """suites/<platform>/<LATEST>.json is what the variants and the protocol produce today."""
    platform, suite = frozen
    committed = load_suite(platform, LATEST)
    assert committed.model_dump(mode="json") == suite.model_dump(mode="json")


def test_dev_suites_carry_no_eval_fields():
    for platform in PROTOCOL:
        dev = load_suite(platform, "dev")
        assert not any(e.evaluated for e in dev.entries)


def test_libero_steps_follow_the_official_suite_limits():
    suite = build_suite("libero", LATEST)
    from platforms.libero.protocol import SOURCE_SUITE

    for entry in (e for e in suite.entries if e.evaluated):
        assert entry.eval_seeds == list(range(25))
        if entry.split is Split.COMPOSITION:
            assert entry.max_steps == 1000
        else:
            expected = 700 if SOURCE_SUITE[entry.base_task] == "libero_10" else 600
            assert entry.max_steps == expected
    steps = Counter(e.max_steps for e in suite.entries if e.evaluated)
    assert set(steps) == {600, 700, 1000}


def test_robocasa_step_limits_by_split():
    rc = build_suite("robocasa365", LATEST)
    expected = {Split.COMPOSITION: 1500, Split.NOVEL: 2250}
    for entry in (e for e in rc.entries if e.evaluated):
        assert entry.eval_seeds == list(range(25))
        assert entry.max_steps == expected.get(entry.split, 900)
    # the five official Novel tasks are still candidates and stay out of the frozen suite
    assert not any(e.split is Split.NOVEL for e in rc.entries)
    gr1 = build_suite("robocasa_gr1", LATEST)
    for entry in (e for e in gr1.entries if e.evaluated):
        assert entry.eval_seeds == list(range(100000, 100010))
        assert entry.max_steps == (1440 if entry.split is Split.COMPOSITION else 720)


def test_robotwin_and_robodojo_use_their_own_step_limits():
    rt = build_suite("robotwin", LATEST)
    for entry in (e for e in rt.entries if e.evaluated):
        assert entry.max_steps is None
        assert entry.eval_seeds == sorted(entry.eval_seeds)
        assert min(entry.eval_seeds) >= 100000
    rd = build_suite("robodojo", LATEST)
    for entry in (e for e in rd.entries if e.evaluated):
        assert entry.max_steps is None
        assert entry.eval_seeds == entry.seeds


def test_robotwin_counterfactual_partners_share_their_eval_seeds():
    """Seeds were kept only when the reference solver solved every group member."""
    data = json.loads((ROOT / "platforms/robotwin/eval_seeds.json").read_text())["entries"]
    groups = {}
    for entry in collect_entries("robotwin"):
        if entry.counterfactual_group:
            groups.setdefault(entry.counterfactual_group, []).append(entry.entry_id)
    for members in groups.values():
        assert len({tuple(data[m]["eval_seeds"]) for m in members}) == 1


def test_robotwin_protocol_refuses_changed_entries(monkeypatch):
    import platforms.robotwin.protocol as protocol

    entries = collect_entries("robotwin")
    first = entries[0]
    changed = first.model_copy(update={"task_kwargs": {**first.task_kwargs, "extra": 1}})
    with pytest.raises(ValueError, match="check them again"):
        protocol.eval_spec(changed, [changed, *entries[1:]])


def test_formal_suite_selects_evaluated_entries_only():
    suite = load_suite("robocasa365", "v1.0")
    entries = evaluated_entries(suite)
    assert entries and all(e.evaluated for e in entries)
    b = next(e for e in suite.entries if not e.evaluated)
    with pytest.raises(ValueError, match="not part of the formal evaluation"):
        evaluated_entries(suite, [b.entry_id])
    with pytest.raises(ValueError, match="unknown entries"):
        evaluated_entries(suite, ["nope"])
    a = entries[0]
    assert evaluated_entries(suite, [a.entry_id]) == [a]
    dev = load_suite("robocasa365", "dev")
    assert len(evaluated_entries(dev)) == len(dev.entries)


def test_episode_seeds_and_steps():
    entry = _entry(eval_seeds=[7, 8, 9], max_steps=600)
    assert episode_seeds(entry) == [7, 8, 9]
    assert episode_seeds(entry, 2) == [7, 8]
    assert episode_seeds(_entry()) == [0, 1]
    base = EvalConfig(max_steps=None, s2_interval=5)
    assert episode_config(base, entry, None).max_steps == 600
    assert episode_config(base, entry, 50).max_steps == 50  # --max-steps wins
    assert episode_config(base, entry, None).s2_interval == 5
    assert episode_config(base, _entry(), None) is base


def test_suites_without_eval_fields_keep_their_run_hash():
    """Runs started before the eval fields existed must still resume (same suite_sha256)."""
    suite = load_suite("robotwin", "dev")
    old = [
        {k: v for k, v in e.items() if k not in ("eval_seeds", "max_steps")}
        for e in suite.model_dump(mode="json")["entries"]
    ]
    assert _suite_entries_for_hash(suite) == old
    assert hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()


def test_report_counts_planned_episodes_of_the_same_suite_only():
    suite = load_suite("robocasa_gr1", "v1.0")
    entries = evaluated_entries(suite)
    a, b = entries[0], entries[1]
    row = {"system": {"s1": "m"}, "suite_version": "v1.0"}
    rows = [
        {**row, "entry_id": a.entry_id, "seed": a.eval_seeds[0], "success": True},
        {**row, "entry_id": a.entry_id, "seed": a.eval_seeds[0], "success": False},  # duplicate
        {**row, "entry_id": a.entry_id, "seed": a.eval_seeds[1], "success": False},
        {**row, "entry_id": b.entry_id, "seed": b.eval_seeds[0], "success": True},
        {**row, "entry_id": a.entry_id, "seed": 7, "success": True},  # not planned
        {
            **row,
            "suite_version": "dev",
            "entry_id": b.entry_id,
            "seed": b.eval_seeds[1],
            "success": True,
        },  # another suite version
    ]
    result = tables(suite, rows)["s1=m"]
    assert result["counted"] == 3
    assert result["planned"] == sum(len(e.eval_seeds) for e in entries)
    assert sum(ok for ok, _ in result["splits"].values()) == 2
    assert tables(suite, rows, any_suite=True)["s1=m"]["counted"] == 4
    assert "3/360 planned episodes" in render("robocasa_gr1", suite, tables(suite, rows))


def test_robotwin_expert_checks_eval_seeds_where_the_evaluation_runs(tmp_path, monkeypatch):
    """An eval seed whose scene the reference solver cannot solve moves to the next derived
    scene seed; development seeds are not expert-checked."""
    import numpy as np

    from platforms.robotwin.adapter import RoboTwinAdapter

    adapter = RoboTwinAdapter(upstream=tmp_path)
    tried, built = [], []

    def expert(entry, task_class, scene_seed, config, task_kwargs, step_budget):
        tried.append(scene_seed)
        return len(tried) > 1  # the first scene fails

    class Env:
        def __init__(self):
            self.evidence = type("E", (), {"result": lambda self, c=None: {"success": False}})()

        def setup_demo(self, seed, **kwargs):
            built.append(seed)

        def set_instruction(self, text):
            pass

    monkeypatch.setattr(adapter, "_expert_solves", expert)
    monkeypatch.setattr(adapter, "_policy_obs", lambda: "obs")
    monkeypatch.setattr(adapter, "check_success", lambda entry: {"success": False})
    monkeypatch.setattr(adapter, "close", lambda: None)
    adapter._classes = {"Task": Env}
    (tmp_path / "env_cfg/task_config").mkdir(parents=True)
    (tmp_path / "env_cfg/task_config/demo_clean.yml").write_text("{}")
    (tmp_path / "assets/embodiments/aloha-agilex").mkdir(parents=True)
    (tmp_path / "assets/embodiments/aloha-agilex/config.yml").write_text("{}")

    entry = _entry(entry_id="RT-X", task="Task", eval_seeds=[100003])
    assert adapter.reset(entry, 100003) == "obs"
    derived = int(np.random.SeedSequence([100003, 1]).generate_state(1)[0])
    assert tried == [100003, derived] and built == [derived]
    assert adapter.scene_seed == derived
    tried.clear(), built.clear()
    assert adapter.reset(_entry(entry_id="RT-X", task="Task"), 100003) == "obs"
    assert tried == [] and built == [100003]
