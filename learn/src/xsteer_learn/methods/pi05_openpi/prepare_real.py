"""Build a v2 prepared directory for one annotated real-robot task.

Inputs are read-only: the task's ``steer.jsonl`` (subtask time spans plus the
annotated first frame), the cleaning census (kept time segments and the
overall task summary) and the raw LeRobot v3 episodes, one directory per
``episode_key``. Output: ``<output-root>/<platform>/{dataset.json,
norm_stats.json, READY.json}``, consumed unchanged by ``train.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .configuration import REAL_PLATFORMS, REAL_ROBOTS, recipe
from .dataset import Dataset

ROBOT_TYPES = {k: v["robot_type"] for k, v in REAL_ROBOTS.items()}
CAMERAS = {k: v["cameras"] for k, v in REAL_ROBOTS.items()}
ACCEPTED_VERDICTS = {"ok", "fixed"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def kept_frames(lo, end, segments, fps):
    """Clip [lo, end) to the kept cleaning segment that overlaps it most."""
    best = (0, lo, lo)
    for seg in segments:
        a = max(lo, math.ceil(seg["start"] * fps - 1e-6))
        b = min(end, math.floor(seg["end"] * fps + 1e-6) + 1)
        if b - a > best[0]:
            best = (b - a, a, b)
    return best[1], best[2]


def episode_meta(platform, root):
    info = json.loads((root / "meta/info.json").read_text())
    spec = recipe(platform, "subtask")
    if info.get("robot_type") != ROBOT_TYPES[platform] or info.get("total_episodes") != 1:
        raise ValueError(f"Unexpected robot or episode count in {root}")
    robot = REAL_ROBOTS[platform]
    dims = (
        ("observation.state", robot.get("native_state_dim", spec["state_dim"])),
        ("action", robot.get("native_action_dim", spec["native_action_dim"])),
    )
    for key, dim in dims:
        if info["features"][key]["shape"] != [dim]:
            raise ValueError(f"{key} is not {dim}D in {root}")
    videos = {}
    for slot, key in CAMERAS[platform].items():
        path = root / info["video_path"].format(video_key=key, chunk_index=0, file_index=0)
        if not path.is_file():
            raise FileNotFoundError(path)
        videos[slot] = str(path)
    data = root / info["data_path"].format(chunk_index=0, file_index=0)
    if not data.is_file():
        raise FileNotFoundError(data)
    return info, str(data), videos


def build_index(platform, task, annotations, census, raw_root):
    fps_expected = 30
    steer = [r for r in rows(annotations / "steer.jsonl") if r.get("verdict") in ACCEPTED_VERDICTS]
    if not steer:
        raise ValueError("No accepted annotations")
    cleaned = {}
    for r in rows(census):
        if r["ds"] == task:
            cleaned[r["ep"]["episode_key"]] = r["ep"]
    by_episode = defaultdict(list)
    for r in steer:
        by_episode[r["episode_key"]].append(r)
    episodes, stages, skipped = [], {}, []
    for key in sorted(by_episode):
        ep = cleaned.get(key)
        if ep is None or not ep["quality"]["final"].startswith("keep"):
            skipped.append([key, "not kept by cleaning"])
            continue
        root = raw_root / key
        info, data, videos = episode_meta(platform, root)
        fps, frames = info["fps"], info["total_frames"]
        if fps != fps_expected:
            raise ValueError(f"Unexpected fps {fps} in {root}")
        summary = (ep.get("qwen") or {}).get("task_summary", "").strip()
        windows = []
        for r in sorted(by_episode[key], key=lambda r: r["index"]):
            prompt = r["instruction"].strip()
            lo = math.ceil(r["start_s"] * fps - 1e-6)
            end = min(frames, math.floor(r["end_s"] * fps + 1e-6) + 1)
            lo, end = kept_frames(lo, end, ep["quality"]["keep_segments"], fps)
            if end - lo < 2 or not prompt:
                skipped.append([r["id"], "empty span or instruction"])
                continue
            overlay = annotations / "img" / f"{r['id']}.jpg"
            if not overlay.is_file():
                raise FileNotFoundError(overlay)
            stages[r["id"]] = dict(
                task=task,
                episode=key,
                index=r["index"],
                start=lo,
                end=end,
                instruction=prompt,
                task_instruction=summary or prompt,
                overlay=str(overlay),
                source_overlay=str(overlay),
                sha256=digest(overlay),
            )
            windows.append([lo, end, prompt, r["id"], end])
        if windows:
            episodes.append(
                dict(
                    task=task,
                    episode=key,
                    file=data,
                    frames=frames,
                    source_index=0,
                    shift=0,
                    videos=videos,
                    windows=windows,
                    **{
                        k: REAL_ROBOTS[platform][k]
                        for k in ("state_columns", "action_columns")
                        if k in REAL_ROBOTS[platform]
                    },
                )
            )
    spec = recipe(platform, "subtask")
    return dict(
        format="xsteer-stateful-stage-v2",
        platform=platform,
        split="train",
        task=task,
        fps=fps_expected,
        cameras=list(CAMERAS[platform]),
        camera_sources=CAMERAS[platform],
        action_horizon=spec["action_horizon"],
        state_dim=spec["state_dim"],
        action_dim=spec["native_action_dim"],
        action_convention="absolute joint targets; joints become deltas to state at sampling",
        temporal_padding=spec["temporal_padding"],
        episodes=episodes,
        stages=stages,
        skipped=skipped,
    )


MIN_QUANTILE_SPAN = 1e-3


def widen_narrow(stats, normalize):
    """Give near-constant dims a +-1 quantile span around their centre.

    Quantile normalization divides by (q99 - q01). A joint that almost never
    moves (e.g. a thumb yaw parked at -1.57) has a ~0 span, so its rare motion
    normalizes to ~1e4 and produces loss spikes. Widening keeps such values O(1).
    """
    q01, q99 = np.array(stats.q01, np.float32), np.array(stats.q99, np.float32)
    narrow = (q99 - q01) < MIN_QUANTILE_SPAN
    centre = (q01 + q99) / 2
    q01[narrow], q99[narrow] = centre[narrow] - 1, centre[narrow] + 1
    fixed = normalize.NormStats(mean=stats.mean, std=stats.std, q01=q01, q99=q99)
    return fixed, np.flatnonzero(narrow).tolist()


def write_stats(out, spec, samples, workers):
    from openpi.shared import normalize

    dataset = Dataset(out, spec, workers=workers)
    try:
        ranges = [[None, None] for _ in dataset.episodes]
        for slot, row in enumerate(dataset.rows):
            entry = ranges[row[0]]
            if entry[0] is None:
                entry[0] = dataset.ends[slot]
            entry[1] = dataset.ends[slot + 1]
        rng = np.random.default_rng(42)
        widths = np.asarray([hi - lo for lo, hi in ranges], float)
        selected = rng.choice(len(ranges), size=(samples + 15) // 16, p=widths / widths.sum())
        ids = []
        for i in selected:
            lo, hi = ranges[i]
            ids.extend(rng.integers(lo, hi, size=min(16, samples - len(ids))))
        ids = np.sort(ids)
        running = {key: normalize.RunningStats() for key in ("state", "actions")}
        for offset in range(0, len(ids), 256):
            batch = dataset.fetch(ids[offset : offset + 256], include_images=False)
            for key, stats in running.items():
                stats.update(batch[key])
        stats, widened = {}, {}
        for key, run in running.items():
            stats[key], widened[key] = widen_narrow(run.get_statistics(), normalize)
        normalize.save(out, stats)
        return len(dataset), len(dataset.episodes), len(ids), widened
    finally:
        dataset.close()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("platform", choices=REAL_PLATFORMS)
    p.add_argument("--task", required=True, help="Annotated task code, e.g. C02")
    p.add_argument("--annotations", type=Path, required=True, help="Directory with steer.jsonl")
    p.add_argument("--census", type=Path, required=True, help="Cleaning census.jsonl")
    p.add_argument("--raw-root", type=Path, required=True, help="Holds <episode_key>/meta/...")
    p.add_argument("--output-root", type=Path, required=True)
    p.add_argument("--samples", type=int, default=50000)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    out = (a.output_root / a.platform).resolve()
    if out.exists():
        raise FileExistsError("Prepared output already exists; use a new directory")
    index = build_index(a.platform, a.task, a.annotations, a.census, a.raw_root)
    if not index["episodes"]:
        raise ValueError("No usable episodes")
    out.mkdir(parents=True)
    index["source_annotations_sha256"] = digest(a.annotations / "steer.jsonl")
    atomic(out / "dataset.json", index)
    spec = recipe(a.platform, "subtask")
    spec["data_root"] = str(out)
    samples, episodes, frames, widened = write_stats(out, spec, a.samples, a.workers)
    marker = dict(
        platform=a.platform,
        task=a.task,
        schema=spec["schema"],
        samples=samples,
        episodes=episodes,
        stages=len(index["stages"]),
        skipped=len(index["skipped"]),
        normalization_frames=frames,
        widened_quantile_dims=widened,
        dataset_sha256=digest(out / "dataset.json"),
        norm_sha256=digest(out / "norm_stats.json"),
        source_annotations_sha256=index["source_annotations_sha256"],
        source_untouched=True,
    )
    atomic(out / "READY.json", marker)
    print(json.dumps(marker, indent=2))


if __name__ == "__main__":
    main()
