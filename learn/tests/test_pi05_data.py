import hashlib
import json

import numpy as np
import pytest
from PIL import Image

from xsteer_learn.methods.pi05_openpi import dataset as reader
from xsteer_learn.methods.pi05_openpi.configuration import recipe
from xsteer_learn.methods.pi05_openpi.prepare import derive_index


def test_stage_targets_do_not_cross_boundary_and_canvas_uses_task_text(tmp_path, monkeypatch):
    overlay = tmp_path / "source.png"
    Image.fromarray(np.full((4, 4, 3), 137, np.uint8)).save(overlay)
    sha = hashlib.sha256(overlay.read_bytes()).hexdigest()
    original = {
        "platform": "libero",
        "split": "train",
        "cameras": [],
        "episodes": [
            {
                "file": str(tmp_path / "source.h5"),
                "frames": 8,
                "shift": 0,
                "windows": [[0, 3, "pick up the bowl", "a", 3], [3, 8, "place the bowl", "b", 8]],
            }
        ],
        "stages": {
            key: {
                "overlay": str(overlay),
                "sha256": sha,
                "task_instruction": "Place the bowl on the plate.",
            }
            for key in ["a", "b"]
        },
    }
    index = tmp_path / "dataset.json"
    index.write_text(json.dumps(original))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    monkeypatch.setattr(reader, "resize_rgb", lambda x: x)
    for condition in ["subtask", "task_canvas"]:
        ds = reader.Dataset(tmp_path, recipe("libero", condition), workers=1)
        actions = np.arange(8 * 7, dtype=np.float32).reshape(8, 7)
        ds.numeric = lambda _, actions=actions: (np.zeros((8, 8), np.float32), actions)
        try:
            batch = ds.fetch([2, 3], include_images=False)
            np.testing.assert_array_equal(batch["actions"][0], np.repeat(actions[2:3], 10, axis=0))
            np.testing.assert_array_equal(batch["actions"][1, -1], actions[7])
            expected = (
                ["Place the bowl on the plate."] * 2
                if condition == "task_canvas"
                else ["pick up the bowl", "place the bowl"]
            )
            assert batch["prompt"].tolist() == expected
            if condition == "task_canvas":
                np.testing.assert_array_equal(ds.canvas("a"), np.full((4, 4, 3), 137, np.uint8))
        finally:
            ds.close()
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_legacy_stage_join_and_robotwin_shift_are_preserved():
    index = {
        "platform": "robotwin",
        "split": "train",
        "action_horizon": 2,
        "cameras": [],
        "episodes": [
            {
                "task": "task",
                "episode": "demo",
                "frames": 4,
                "shift": 1,
                "file": "/raw/demo.h5",
                "windows": [[0, 2, "pick up object", "s"]],
            }
        ],
    }
    stages = {
        "s": {
            "task": "task",
            "episode": "demo",
            "start": 0,
            "end": 4,
            "overlay": "/raw/canvas.jpg",
            "task_instruction": "Overall task",
        }
    }
    derived = derive_index("robotwin", index, stages, path_map=["/raw=/pfs"])
    assert derived["episodes"][0]["windows"] == [[0, 3, "pick up object", "s", 4]]
    assert derived["episodes"][0]["file"] == "/pfs/demo.h5"
    assert index["episodes"][0]["windows"][0] == [0, 2, "pick up object", "s"]
    stages["s"]["episode"] = "another-demo"
    with pytest.raises(ValueError, match="different episode"):
        derive_index("robotwin", index, stages)


def test_held_out_dojo_tasks_cannot_be_prepared():
    index = {
        "platform": "robodojo",
        "split": "train",
        "action_horizon": 20,
        "episodes": [{"task": "solve_equation"}],
    }
    with pytest.raises(ValueError, match="Held-out"):
        derive_index("robodojo", index, {})


@pytest.mark.parametrize("length,batch", [(63, 8), (9000, 64), (9001, 256), (70, 7)])
def test_sampler_has_no_duplicate_frames_within_an_epoch(length, batch):
    sampler = reader.EpochSampler(length, batch, 42)
    batches = [sampler.ids(i) for i in range(sampler.batches)]
    values = np.concatenate(batches)
    assert len(np.unique(values)) == len(values)
    np.testing.assert_array_equal(reader.EpochSampler(length, batch, 42).ids(1), batches[1])
