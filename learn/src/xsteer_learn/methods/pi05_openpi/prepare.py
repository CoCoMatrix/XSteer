"""Derive stage indexes and normalization from explicit read-only legacy inputs."""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from .configuration import SIM_PLATFORMS as PLATFORMS
from .configuration import recipe
from .dataset import GR1_ACTION_COLUMNS, GR1_STATE_COLUMNS, Dataset
from .paths import remap_index

OPEN_TASKS = {
    "align_blocks",
    "classify_objects_by_language",
    "general_pickup",
    "pick_from_conveyor_by_image",
    "pour_by_language",
    "solve_equation",
    "stack_blocks_by_language",
    "store_tools_in_toolbox",
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def derive_index(platform, index, stages, raw_root=None, path_map=()):
    if index.get("platform") != platform or index.get("split") != "train":
        raise ValueError("Requires the selected platform training split")
    if index.get("stages"):
        raise ValueError("Use an existing v2 prepared directory directly; do not reconvert it")
    result = copy.deepcopy(index)
    old_horizon = result["action_horizon"]
    used = set()
    for e in result["episodes"]:
        if platform == "robodojo" and e["task"] in OPEN_TASKS:
            raise ValueError("Held-out RoboDojo Open task in training index")
        file = Path(e["file"])
        if not file.is_absolute():
            if raw_root is None:
                raise ValueError("Relative source files require --raw-root")
            e["file"] = str(Path(raw_root) / file)
        old_shift = e.get("shift", 0)
        new_shift = 1 if platform == "robotwin" else 0
        e["shift"] = new_shift
        if platform == "robocasa_gr1":
            e.update(state_columns=GR1_STATE_COLUMNS, action_columns=GR1_ACTION_COLUMNS)
        windows = []
        for row in e["windows"]:
            if len(row) != 4:
                raise ValueError("Expected legacy [lo, hi, prompt, stage] windows")
            lo, hi, prompt, stage = row
            end = hi + old_horizon + old_shift - 1
            annotation = stages[stage]
            if not lo < end <= e["frames"] or end > annotation["end"] or lo < annotation["start"]:
                raise ValueError("Annotation/window boundary mismatch")
            if annotation["task"] != e["task"] or str(annotation["episode"]) != str(e["episode"]):
                raise ValueError("Stage belongs to a different episode")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("Empty subtask")
            windows.append([lo, end - new_shift, prompt, stage, end])
            used.add(stage)
        e["windows"] = windows
    selected = {}
    for stage in sorted(used):
        item = dict(stages[stage])
        if not item.get("task_instruction", "").strip():
            raise ValueError("Empty overall task")
        item.setdefault("source_overlay", item["overlay"])
        selected[stage] = item
    spec = recipe(platform, "subtask")
    result.update(
        format="xsteer-stateful-stage-v2",
        action_horizon=spec["action_horizon"],
        state_dim=spec["state_dim"],
        action_dim=spec["native_action_dim"],
        temporal_padding=spec["temporal_padding"],
        stages=selected,
        coverage=(
            "Retain eligible episodes/stages and recover owned span ends. "
            "Repeat last action at stage end; previously excluded stages remain excluded."
        ),
    )
    return remap_index(result, path_map)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("platform", choices=PLATFORMS)
    p.add_argument("--source-index", type=Path, required=True)
    p.add_argument("--canvas-index", type=Path, required=True)
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--raw-root", type=Path)
    p.add_argument("--path-map", action="append", default=[])
    p.add_argument("--samples", type=int, default=50000)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    if a.samples < 1 or a.workers < 1:
        p.error("samples and workers must be positive")
    out = (a.output_root / a.platform).resolve()
    for source in [a.source_index, a.canvas_index]:
        parent = source.resolve().parent
        if out == parent or out.is_relative_to(parent) or parent.is_relative_to(out):
            p.error("Derived output must be separate from source index directories")
    if out.exists():
        raise FileExistsError("Prepared output already exists; use a new directory")
    # Load/validate every annotation join before creating any derived output.
    raw = json.loads(a.source_index.read_text())
    stages = json.loads(a.canvas_index.read_text())["stages"]
    index = derive_index(a.platform, raw, stages, a.raw_root, a.path_map)
    sources = {e["file"] for e in index["episodes"]}
    sources.update(v for e in index["episodes"] for v in e.get("videos", {}).values())
    sources.update(s["overlay"] for s in index["stages"].values())

    def exists(path):
        if not Path(path).is_file():
            raise FileNotFoundError(path)

    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(exists, sorted(sources)))
    from openpi.shared import normalize

    out.mkdir(parents=True)
    index.update(
        source_index_sha256=digest(a.source_index), source_canvas_sha256=digest(a.canvas_index)
    )
    atomic(out / "dataset.json", index)
    spec = recipe(a.platform, "subtask")
    dataset = Dataset(out, spec, workers=a.workers)
    try:
        ranges = [[None, None] for _ in dataset.episodes]
        for slot, row in enumerate(dataset.rows):
            entry = ranges[row[0]]
            if entry[0] is None:
                entry[0] = dataset.ends[slot]
            entry[1] = dataset.ends[slot + 1]
        if any(lo is None for lo, _ in ranges):
            raise ValueError("Episode has no eligible stages")
        rng = np.random.default_rng(42)
        widths = np.asarray([hi - lo for lo, hi in ranges], float)
        selected = rng.choice(len(ranges), size=(a.samples + 15) // 16, p=widths / widths.sum())
        ids = []
        for i in selected:
            lo, hi = ranges[i]
            ids.extend(rng.integers(lo, hi, size=min(16, a.samples - len(ids))))
        ids = np.sort(ids)
        running = {key: normalize.RunningStats() for key in ("state", "actions")}
        for offset in range(0, len(ids), 256):
            batch = dataset.fetch(ids[offset : offset + 256], include_images=False)
            for key, stats in running.items():
                stats.update(batch[key])
        normalize.save(out, {key: stats.get_statistics() for key, stats in running.items()})
        marker = dict(
            platform=a.platform,
            schema=spec["schema"],
            samples=len(dataset),
            episodes=len(dataset.episodes),
            stages=len(index["stages"]),
            normalization_frames=len(ids),
            dataset_sha256=digest(out / "dataset.json"),
            norm_sha256=digest(out / "norm_stats.json"),
            source_index_sha256=digest(a.source_index),
            source_canvas_sha256=digest(a.canvas_index),
            source_untouched=True,
        )
        atomic(out / "READY.json", marker)
        print(json.dumps(marker, indent=2))
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
