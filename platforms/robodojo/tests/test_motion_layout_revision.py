"""The approved right-pickup layouts must remain exact upstream files."""

import json
from hashlib import sha256

import pytest

from platforms.robodojo.tasks._motion_layout import LAYOUTS, pinned_layout_path
from platforms.robodojo.variants.instruct.motion import TASK_BUILDERS


@pytest.mark.parametrize(
    "mother,index,source,target",
    [
        ("deposit_coin", 2, "coin0", "piggy_bank"),
        ("insert_key", 1, "key", "slot"),
        ("plug_in_charger", 1, "charger", "socket"),
    ],
)
def test_approved_official_layout_and_entry_mapping(mother, index, source, target):
    task = mother + "_motion"
    entry = TASK_BUILDERS[task]()[0]
    assert entry.task == task
    # Seed 0 is the explicit pilot mapping, not the upstream file index.
    assert entry.seeds[0] == 0 and len(entry.seeds) == 25
    assert entry.task_kwargs["official_layout_index"] == index
    path = pinned_layout_path(mother, index)
    assert sha256(path.read_bytes()).hexdigest() == LAYOUTS[mother][index]
    layout = json.loads(path.read_text())
    objects = {
        record["label"]: record
        for kind in ("Rigid", "Geometry")
        for records in layout.get(kind, {}).values()
        for record in records
    }
    assert objects[source]["default_pos"][0] > 0
    assert objects[target]["default_pos"][0] < 0
    sources = json.loads(path.parent.with_suffix(".sources.json").read_text())
    record = sources["layouts"][0]
    assert record["official_layout_index"] == index
    assert record["sha256"] == LAYOUTS[mother][index]
    from platforms.robodojo.tasks._seed_layouts import seed_layouts

    pinned = seed_layouts(task)
    assert pinned[0] == path
    assert set(entry.seeds) <= set(pinned)
    # Every evaluation seed keeps source and target on opposite sides, so a handover is needed.
    for seed in entry.seeds:
        layout = json.loads(pinned[seed].read_text())
        objects = {
            r["label"]: r
            for kind in ("Rigid", "Geometry")
            for rs in layout.get(kind, {}).values()
            for r in rs
        }
        assert objects[source]["default_pos"][0] * objects[target]["default_pos"][0] < 0


@pytest.mark.parametrize("index", [True, 1.0, "1", -1, 99])
def test_unapproved_layout_cannot_silently_fall_back(index):
    with pytest.raises(ValueError):
        pinned_layout_path("insert_key", index)


def test_corrupt_pinned_copy_is_rejected(tmp_path, monkeypatch):
    import platforms.robodojo.tasks._motion_layout as module

    mock_module = tmp_path / "tasks" / "_motion_layout.py"
    copy = tmp_path / "env" / "layouts" / "deposit_coin_motion" / "2.json"
    copy.parent.mkdir(parents=True)
    copy.write_text('{"changed": true}')
    monkeypatch.setattr(module, "__file__", str(mock_module))
    with pytest.raises(ValueError, match="differs from upstream"):
        module.pinned_layout_path("deposit_coin", 2)
