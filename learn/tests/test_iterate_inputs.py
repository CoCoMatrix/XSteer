import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from policies.native_history import ModelHistory


def test_new_episode_and_warm_input(tmp_path):
    history = ModelHistory(tmp_path)
    history.reset(7)
    a = history.directory

    class Frame:
        def detach(self):
            return self

        def cpu(self):
            return self

        def float(self):
            return self

        def numpy(self):
            return np.ones((3, 2, 2), dtype=np.float32)

    for step in range(3):
        history.write(dict(step=step, instruction="Move"), {}, np.zeros(2), encoder_frame=Frame())
    history.reset(7)
    assert a != history.directory
    np.savez(tmp_path / "actions.npz", simulation_seconds=[1.0, 2.0, 3.0])
    record = dict(
        control_steps=3,
        instruction="Move",
        history=dict(model_inputs=a.name, executed_actions="actions.npz"),
    )
    src = tmp_path / "source.json"
    src.write_text(json.dumps(record))
    subprocess.run(
        [
            sys.executable,
            "-m",
            "policies.iterate_visual",
            "--record",
            str(src),
            "--root",
            str(tmp_path),
            "--condition",
            "warm",
            "--seed",
            "7",
            "--output",
            str(tmp_path / "warm"),
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )
    with np.load(tmp_path / "warm/frames.npz") as bundle:
        assert bundle["steps"].tolist() == [0, 1, 2]
        assert bundle["simulation_seconds"].tolist() == [0, 1, 2]


def test_text_changes_only_the_policy_instruction():
    from unittest.mock import Mock

    from policies.serve_iterate import TextCondition

    model = Mock()
    condition = TextCondition(model, {"instruction": "Place cup", "summary": "Grip slipped."})
    obs = {"instruction": "Place cup", "step": 0}
    condition.act(obs)
    condition.observe(obs)
    expected = {"instruction": "Place cup Previous episode: Grip slipped.", "step": 0}
    model.act.assert_called_once_with(expected)
    model.observe.assert_called_once_with(expected)
    assert obs["instruction"] == "Place cup"
