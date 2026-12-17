from platforms.dexjoco.tasks.sequence import ButtonSequence


def test_held_key_is_not_repeated_and_release_allows_next_digit():
    seq = ButtonSequence((1, 3, 2))
    for pressed in [{1}, {1}, set(), {3}, set(), {2}]:
        seq.update(pressed, held=True)
    assert seq.complete
    assert seq.entered == [1, 3, 2]


def test_overlapping_keys_are_rejected_even_with_one_new_edge():
    seq = ButtonSequence((1, 3, 2))
    seq.update({1}, held=True)
    seq.update({1, 3}, held=True)
    assert seq.failure == "simultaneous_buttons"
    assert not seq.complete


def test_wrong_order_latches_and_cannot_retry():
    seq = ButtonSequence((1, 3, 2))
    for pressed in [{2}, set(), {1}, set(), {3}, set(), {2}]:
        seq.update(pressed, held=True)
    assert seq.failure == "wrong_sequence"
    assert not seq.complete


def test_button_contact_without_grasp_is_not_success():
    seq = ButtonSequence((1, 3, 2))
    seq.update({1}, held=False)
    assert seq.failure == "button_without_grasp"


def test_same_recorded_events_distinguish_the_two_targets():
    a, b = ButtonSequence((1, 3, 2)), ButtonSequence((2, 1, 3))
    for pressed in [{1}, set(), {3}, set(), {2}]:
        for seq in [a, b]:
            seq.update(pressed, held=True)
    assert a.complete and not b.complete
