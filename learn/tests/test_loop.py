import pytest
from fakes import LineAdapter, SideExecutor, TryOtherSideBrain, entry
from xsteer.schema.suite import Split, Track

from xsteer_learn import PassThrough, System, run_instruct, run_iterate
from xsteer_learn.results import Record, summarize


def _records(system: System, entries) -> list[Record]:
    adapter, records = LineAdapter(), []
    for e in entries:
        for seed in e.seeds:
            r = run_instruct(adapter, e, seed, system, max_steps=6)[0]
            records.append(
                Record(
                    run_id="t",
                    suite_version="dev",
                    entry_id=e.entry_id,
                    seed=seed,
                    system=system.describe(),
                    success=r.success,
                    git_commit="t",
                    platform="fake",
                    track="instruct",
                    split=e.split.value,
                    group=e.counterfactual_group,
                    steps=r.steps,
                )
            )
    return records


def test_following_the_cue_solves_the_pair():
    follower = System("follower", PassThrough(), SideExecutor())
    rows = summarize(_records(follower, [entry("left"), entry("right")]))
    assert rows[0]["success"] == 1.0 and rows[0]["pair_solved"] == 1.0


def test_ignoring_the_cue_never_solves_a_pair():
    habit = System("habit", PassThrough(), SideExecutor(habit="right"))
    rows = summarize(_records(habit, [entry("left"), entry("right")]))
    assert rows[0]["success"] == 0.5 and rows[0]["pair_solved"] == 0.0


def test_the_brain_only_sends_declared_slots():
    class CanvasBrain(PassThrough):
        def plan(self, obs, history):
            from xsteer.schema.command import CanvasSlot, SteerCommand

            return SteerCommand(
                t=0, trigger="start", canvas=CanvasSlot(camera="main", point=(0.5, 0.5))
            )

    system = System("bad", CanvasBrain(), SideExecutor())
    with pytest.raises(ValueError, match="does not accept slots"):
        run_instruct(LineAdapter(), entry("left"), 0, system, max_steps=6)


def test_the_brain_is_requeried_on_the_interval():
    system = System("follower", PassThrough(), SideExecutor(), query_every=3)
    rollout = run_instruct(LineAdapter(), entry("right"), 0, system, max_steps=6)[0]
    assert rollout.success and [c.trigger for c in rollout.commands] == ["start"]
    rollout = run_instruct(
        LineAdapter(),
        entry("left"),
        0,
        System("h", PassThrough(), SideExecutor(habit="right"), query_every=3),
        max_steps=9,
    )[0]
    assert [c.trigger for c in rollout.commands] == ["start", "interval", "interval"]


@pytest.mark.parametrize(
    "condition, attempts_to_solve", [("real", 2), ("blind", None), ("placebo", None)]
)
def test_iterate_record_conditions(condition, attempts_to_solve):
    hidden = entry("left", track=Track.ITERATE, split=Split.RETRY, hidden="right")
    system = System("retry", TryOtherSideBrain(), SideExecutor())
    rollouts = run_iterate(LineAdapter(), hidden, 0, system, max_steps=6, condition=condition)
    solved = next((i + 1 for i, r in enumerate(rollouts) if r.success), None)
    assert solved == attempts_to_solve
    assert len(rollouts) == (attempts_to_solve or 3)
