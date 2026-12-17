"""Sequence correctness must survive wrong order, repeats, and identical final goals."""

from copy import deepcopy

from platforms.robotwin.tasks.composition_sequence import SequenceMonitor, is_subsequence, monitors
from platforms.robotwin.variants.instruct.composition import build


def test_noncontiguous_subsequence_and_order():
    assert is_subsequence(["pick", "place"], ["pick", "lift", "place"])
    assert not is_subsequence(["place", "pick"], ["pick", "lift", "place"])


def test_same_finished_goals_do_not_erase_wrong_order():
    pair = monitors()
    for step, stage in enumerate((0, 1, 2)):
        for monitor in pair.values():
            monitor.observe({stage}, {stage}, step)
    assert pair["A"].success
    assert not pair["B"].success
    for step, stage in enumerate((2, 1, 0), 3):
        pair["B"].observe({stage}, {stage}, step)
    assert not pair["B"].success


def test_future_stage_started_before_current_finished_is_failure():
    monitor = SequenceMonitor((0, 1, 2))
    monitor.observe({0}, set(), 0)
    monitor.observe({1}, {0}, 1)
    assert monitor.violation == dict(step=1, expected=0, actual=1)


def test_final_state_without_actions_is_not_a_completed_sequence():
    monitor = SequenceMonitor((0, 1, 2))
    monitor.observe(set(), {0, 1, 2}, 10)
    assert not monitor.success and monitor.cursor == 0


def test_snapshot_copy_restores_progress_and_violation():
    monitor = SequenceMonitor((0, 1, 2))
    monitor.observe({0}, {0}, 0)
    saved = deepcopy(monitor)
    monitor.observe({2}, {2}, 1)
    assert monitor.violation
    for stage in (1, 2):
        saved.observe({stage}, {stage}, stage)
    assert saved.success


def test_four_pairs_share_fixture_and_differ_only_in_order():
    entries = build()
    assert len(entries) == 8
    for first, second in zip(entries[::2], entries[1::2], strict=True):
        assert first.task == second.task
        assert first.seeds == second.seeds
        assert first.counterfactual_group == second.counterfactual_group
        assert first.instruction != second.instruction
        assert first.reference_plan == list(reversed(second.reference_plan))
        assert first.acceptance.value == second.acceptance.value == "accepted"


def test_audit_allows_overlapping_arm_intervals_in_either_order():
    from platforms.robotwin.tasks.audit_composition import matches_episode

    def stage(kind, label, start, end):
        return dict(
            stage=kind, start=start, end=end, provenance={"language_binding": {"label": label}}
        )

    training = [
        stage("pick", "cube", 0, 10),
        stage("place", "cube", 10, 40),
        stage("interact", "cabinet", 15, 45),
    ]
    assert matches_episode([("pick", "cube"), ("interact", "cabinet"), ("place", "cube")], training)
    assert not matches_episode([("interact", "cabinet"), ("pick", "cube")], training)


def test_unknown_training_labels_cannot_hide_a_subsequence_collision():
    from platforms.robotwin.tasks.audit_composition import matches_episode

    training = [dict(stage="pick", start=0, end=10, provenance={"language_binding": None})]
    assert matches_episode([("pick", "phone")], training, wildcard=True)
    assert not matches_episode([("pick", "phone")], training)


def test_policy_metrics_use_matched_singles_and_mutual_pair_success():
    import pytest

    from platforms.robotwin.tasks.composition_metrics import summarize

    rows = []
    for seed in (0, 1):
        for condition in ("A", "B"):
            rows.append(
                dict(
                    policy="example-policy",
                    fixture="desk",
                    seed=seed,
                    condition=condition,
                    mode="chain",
                    success=seed == 0 or condition == "A",
                )
            )
        for stage in range(3):
            rows.append(
                dict(
                    policy="example-policy",
                    fixture="desk",
                    seed=seed,
                    stage=stage,
                    mode="single-stage",
                    success=stage == 0 or seed == 0,
                )
            )
    result = summarize(rows)[0]
    assert result["chain_success_rate"] == 0.75
    assert result["pair_solved_rate"] == 0.5
    assert result["product_null"] == 0.25
    with pytest.raises(ValueError, match="controls"):
        summarize(rows[:-1])
    with pytest.raises(ValueError, match="Oracle"):
        summarize([dict(rows[0], policy="oracle")])


def test_snapshot_monitor_values_compare_equal_after_deepcopy():
    from xsteer.check_task import _same_state

    state = {"monitors": monitors()}
    state["monitors"]["A"].observe({0}, {0}, 1)
    assert _same_state(state, deepcopy(state))


def test_handover_requires_airborne_overlap_and_release_by_source():
    from platforms.robotwin.tasks.composition_sequence import HandoverMonitor

    monitor = HandoverMonitor()
    for held in ({"left"}, {"left", "right"}, {"right"}):
        monitor.observe(held, supported=False)
    assert monitor.complete
    assert deepcopy(monitor) == monitor


def test_table_regrasp_and_reverse_transfer_are_not_left_to_right_handover():
    from platforms.robotwin.tasks.composition_sequence import HandoverMonitor

    monitor = HandoverMonitor()
    monitor.observe({"left"}, supported=False)
    monitor.observe(set(), supported=True)
    monitor.observe({"right"}, supported=False)
    assert not monitor.complete
    for held in ({"right"}, {"left", "right"}, {"left"}):
        monitor.observe(held, supported=False)
    assert not monitor.complete


def test_inventory_union_does_not_invent_a_third_actor():
    from platforms.robotwin.tasks.audit_composition_inventory import can_coexist, inventory

    source = """
def load_actors(self):
    models = ['047_mouse', '048_stapler', '077_phone']
    self.a = create_actor(modelname=np.random.choice(models))
    self.b = create_actor(modelname=np.random.choice(models))
"""
    row = inventory(source)
    assert not row["unsupported_calls"]
    assert not can_coexist(("047_mouse", "048_stapler", "077_phone"), row["slots"])
    repeated = source.replace("    self.b =", "    for i in range(3):\n        self.b =")
    assert can_coexist(("047_mouse", "048_stapler", "077_phone"), inventory(repeated)["slots"])


def test_unknown_native_helper_cannot_prove_composition_exclusion():
    from platforms.robotwin.tasks.audit_composition_inventory import can_coexist, inventory

    row = inventory("def load_actors(self):\n    self.spawn_external_objects()\n")
    assert row["unsupported_calls"]
    assert can_coexist(("047_mouse", "048_stapler", "077_phone"), row["slots"])
