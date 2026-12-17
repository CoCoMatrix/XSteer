from pathlib import Path

import pytest

from xsteer_learn.methods.pi05_openpi.configuration import CONDITIONS, SIM_PLATFORMS, recipe
from xsteer_learn.methods.pi05_openpi.options import arguments, resolved_spec
from xsteer_learn.methods.pi05_openpi.paths import mappings, remap_index, translate

REPO = Path(__file__).resolve().parents[1]


def test_ten_independent_recipes():
    configs = sorted((REPO / "configs/pi05_openpi").glob("*.yaml"))
    assert len(configs) == 10
    seen = set()
    for config in configs:
        args = arguments(["--config", str(config), "--inspect"])
        spec = resolved_spec(args)
        seen.add((spec["platform"], spec["condition"]))
        assert spec["discrete_state_input"] and spec["freeze"] == "none"
        assert (args.batch, args.devices, args.steps, args.save_every) == (64, 8, 30000, 6000)
        assert spec["text_level"] == ("task" if spec["condition"] == "task_canvas" else "subtask")
        assert spec["action_horizon"] == (10 if spec["platform"] == "libero" else 50)
    assert seen == {(p, c) for p in SIM_PLATFORMS for c in ("subtask", "task_canvas")}


def test_real_robot_example_configs():
    configs = sorted((REPO / "configs/pi05_real").glob("*.yaml"))
    seen = set()
    for config in configs:
        args = arguments(["--config", str(config), "--inspect"])
        spec = resolved_spec(args)
        seen.add(spec["condition"])
        assert spec["platform"] == "piper" and spec["state_dim"] == 14
        assert spec["text_level"] == ("subtask" if spec["condition"] == "subtask" else "task")
        assert bool(spec.get("rtc_max_delay")) == (spec["condition"] == "task")
    assert seen == set(CONDITIONS)


def test_explicit_overrides_and_path_resolution(tmp_path):
    args = arguments(
        [
            "libero",
            "--condition",
            "subtask",
            "--run",
            "new-run",
            "--batch",
            "32",
            "--devices",
            "4",
            "--save-every",
            "1000",
            "--prepared-root",
            str(tmp_path / "prepared"),
            "--checkpoint-root",
            str(tmp_path / "outputs"),
        ]
    )
    spec = resolved_spec(args)
    assert (spec["global_batch"], spec["fsdp_devices"], spec["save_every"]) == (32, 4, 1000)
    assert spec["data_root"] == str(tmp_path / "prepared/libero")
    assert spec["checkpoint_root"] == str(tmp_path / "outputs")
    assert recipe("libero", "subtask")["save_every"] == 6000


@pytest.mark.parametrize(
    "flags",
    [
        ["--batch", "7"],
        ["--save-every", "0"],
        ["--prefetch", "5"],
        ["--run", "../existing"],
        ["--seed", "-1"],
    ],
)
def test_invalid_job_is_rejected(flags):
    with pytest.raises(SystemExit):
        arguments(["libero", "--condition", "subtask", "--check", *flags])


def test_unknown_config_field_is_not_silently_ignored(tmp_path):
    config = tmp_path / "bad.yaml"
    config.write_text("platform: libero\ncondition: subtask\nbtach: 256\n")
    with pytest.raises(SystemExit):
        arguments(["--config", str(config), "--check"])


def test_path_mapping_is_prefix_bounded_and_does_not_modify_source():
    rules = mappings(["/old=/new", "/old/specific=/chosen"])
    assert translate("/old/specific/a.h5", rules) == "/chosen/a.h5"
    assert translate("/oldest/a.h5", rules) == "/oldest/a.h5"
    original = {
        "episodes": [{"file": "/old/x.h5", "videos": {"rgb": "/old/x.mp4"}}],
        "stages": {"a": {"overlay": "/old/c.jpg", "source_overlay": "/old/s.jpg"}},
    }
    changed = remap_index(original, ["/old=/new"])
    assert changed["episodes"][0]["file"] == "/new/x.h5"
    assert changed["stages"]["a"]["source_overlay"] == "/new/s.jpg"
    assert original["episodes"][0]["file"] == "/old/x.h5"
    with pytest.raises(ValueError):
        mappings(["relative=/absolute"])
