"""CPU checks for Motion delivery wiring; no claim of simulator execution."""

import json
import shutil

import pytest

from platforms.robodojo.tasks._motion_layout import LAYOUTS
from platforms.robodojo.tasks._motion_scene import LAYOUT_SHA256, raised_layout
from platforms.robodojo.tools.validate_motion_task import PLATFORM_ROOT, audit_task
from platforms.robodojo.variants.instruct.motion import TASK_BUILDERS, build


@pytest.mark.parametrize("task", TASK_BUILDERS)
def test_task_delivery_has_pinned_assets_entries_and_matching_runtime(task):
    report = audit_task(task)
    assert report["passed"]
    assert not report["installed_assets_verified"]
    assert not report["archived_evidence_verified"]
    entries = TASK_BUILDERS[task]()
    assert {e.task for e in entries} == {task}
    assert {e.entry_id for e in entries} == set(report["entry_ids"])
    index = entries[0].task_kwargs.get("official_layout_index", 0)
    expected_hash = (
        LAYOUTS[entries[0].base_task][index]
        if index
        else LAYOUT_SHA256.get(entries[0].base_task, LAYOUTS["deposit_coin"][0])
    )
    assert report["layout_sha256"] == expected_hash


def test_grouping_preserves_generated_suite_and_only_declared_bottle_pair():
    suite = json.loads((PLATFORM_ROOT.parents[1] / "suites/robodojo/dev.json").read_text())
    actual = {e.entry_id: e.model_dump(mode="json", exclude_none=True) for e in build()}
    expected = {e["entry_id"]: e for e in suite["entries"] if e["split"] == "motion"}
    assert actual == expected
    assert len(actual) == 9
    groups = [e for e in actual.values() if e.get("counterfactual_group")]
    assert len(groups) == 2
    assert {e["task_kwargs"]["grasp_half"] for e in groups} == {"upper", "lower"}


@pytest.mark.parametrize(
    "task",
    ("hang_mugs_motion", "put_bottles_into_dustbin_motion", "sort_nesting_dolls_by_size_motion"),
)
def test_checked_in_height_layout_is_native_and_z_offset_is_applied_once(task):
    sources = json.loads((PLATFORM_ROOT / "env/layouts" / f"{task}.sources.json").read_text())
    pin = sources["layouts"][0]
    layout = json.loads((PLATFORM_ROOT / "env/layouts" / pin["local_path"]).read_text())
    change = pin["runtime_changes"]
    raised = raised_layout(layout, change["labels"], change["z_offset_m"])
    for category, records in layout["Rigid"].items():
        for original, modified in zip(records, raised["Rigid"][category], strict=True):
            if original["label"] in change["labels"]:
                assert modified["default_pos"][2] - original["default_pos"][2] == pytest.approx(
                    change["z_offset_m"]
                )
                modified["default_pos"][2] = original["default_pos"][2]
    assert raised == layout


@pytest.fixture
def copied_platform(tmp_path):
    target = tmp_path / "platforms/robodojo"
    shutil.copytree(PLATFORM_ROOT, target, ignore=shutil.ignore_patterns("__pycache__"))
    return target


def test_preflight_rejects_changed_layout(copied_platform):
    path = copied_platform / "env/layouts/hang_mugs_motion/0.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Pinned layout bytes changed"):
        audit_task("hang_mugs_motion", platform_root=copied_platform)


def test_preflight_rejects_wrong_revision(copied_platform):
    path = copied_platform / "env/layouts/hang_mugs_motion.sources.json"
    data = json.loads(path.read_text())
    data["revision"] = "unverified"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Asset revision drift"):
        audit_task("hang_mugs_motion", platform_root=copied_platform)


def test_preflight_rejects_changed_runtime(copied_platform):
    path = copied_platform / "tasks/hang_mugs_motion.py"
    path.write_text(path.read_text() + "\n# edited after acceptance\n")
    with pytest.raises(ValueError, match="Validated runtime source changed"):
        audit_task("hang_mugs_motion", platform_root=copied_platform)


def test_preflight_rejects_validation_for_other_prompt(copied_platform):
    path = copied_platform / "tasks/docs/hang_mugs_motion/VALIDATION.json"
    data = json.loads(path.read_text())
    data["entries"][0]["entry"]["instruction"] = "A different task."
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Validated SuiteEntry changed"):
        audit_task("hang_mugs_motion", platform_root=copied_platform)


def test_asset_verification_does_not_populate_missing_workspace(tmp_path):
    with pytest.raises(ValueError, match="Missing or invalid assets"):
        audit_task("hang_mugs_motion", robodojo_root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_revision_uses_package_pin_without_writing_original_assets(tmp_path, monkeypatch):
    from platforms.robodojo.tools import validate_motion_task as module

    task = "insert_key_motion"
    source = json.loads((PLATFORM_ROOT / "env/layouts" / f"{task}.sources.json").read_text())
    selected = source["layouts"][0]["upstream_path"]
    original_valid = module.valid

    def only_selected_layout(path, item):
        # All other installed assets are outside this fixture's scope.
        if item["rfilename"] == selected:
            return original_valid(path, item)
        return True

    monkeypatch.setattr(module, "valid", only_selected_layout)
    report = audit_task(task, robodojo_root=tmp_path)
    assert report["passed"] and selected in report["packaged_layout_inputs"]
    assert list(tmp_path.iterdir()) == []
    # A corrupt existing original must be reported, never silently bypassed.
    original = tmp_path / selected
    original.parent.mkdir(parents=True)
    original.write_bytes(b"corrupt original")
    with pytest.raises(ValueError, match="Missing or invalid assets"):
        audit_task(task, robodojo_root=tmp_path)
    assert original.read_bytes() == b"corrupt original"
