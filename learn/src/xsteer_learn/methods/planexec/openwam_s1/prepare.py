"""Prepare g1 subtasks for OpenWAM training: a local copy of what training reads online.

    python -m xsteer_learn.methods.planexec.openwam_s1.prepare --platform robotwin \
        --run <g1 annotation run> --raw-root <RoboTwin demo_clean, bench raw layout> --output <dir>
    python -m xsteer_learn.methods.planexec.openwam_s1.prepare --platform libero \
        --run <libero-g1 run> --raw-root <LIBERO raw: <suite>/<task>_demo.hdf5> --output <dir>
    python -m xsteer_learn.methods.planexec.openwam_s1.prepare --platform robodojo \
        --run <robodojo-g1 run> --raw-root <HF RoboDojo: <task>/arx_x5/data/*.hdf5> --output <dir>

The g1 run is either layout: run*/<task>/manifest.json (robotwin; a later run_retry* overrides
an earlier run) or one manifest.json at the run root (libero and the other G1 runs).
Stages with training_accepted false are left out.

Writes
    index.jsonl            one row per subtask: id, task, episode, start, end, hdf5, group (the
                           episode's HDF5 group, "" = file root), text (L_rich, or the stage's
                           instruction where the run has no L_rich.json: robodojo), stage,
                           object_label, destination_label, instruction
    steer/<id>/            steer.json, start.jpg, goal.png of the subtask (copied, small), so
                           training draws the canvas online without reading the annotation store
    normalization_stats.npy  {"platform", "eef": {"min", "max"}[, "eef_state": {...}]}: per-dim
                           range of the platform's action vector (and of its proprio where that
                           is a different vector) over every row of every episode used (rot6d
                           dims are pinned at load time); "platform" selects platforms.py's
                           spec in training and, copied into the checkpoint, in inference

Unlike the LingBot conversion nothing is encoded here: OpenWAM encodes video, text and the
prefix images online, so the drawing (canvas renderer) and the text source stay choices of
the training run.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import h5py
import numpy as np

from ..lingbot_va.convert import stage_records as task_dir_stage_records
from . import platforms
from .common import save_stats

STEER_FILES = ("steer.json", "start.jpg", "goal.png")


def stage_records(run) -> list[dict]:
    """[{stage: manifest row, steer: its steer dir}] of a g1 run in either layout."""
    run = Path(run)
    if not (run / "manifest.json").exists():
        return task_dir_stage_records(run)
    located = {}
    for part in sorted((run / "parts").iterdir()):
        for name in os.listdir(part):
            located[name] = part / name / "steer"
    rows = json.loads((run / "manifest.json").read_text())["stages"]
    return [
        dict(stage=row, steer=str(located[row["id"]]))
        for row in sorted(rows, key=lambda r: r["id"])
        if row["id"] in located
    ]


def accepted(record) -> bool:
    stage = record["stage"]
    flag = stage.get("training_accepted")
    if flag is None:
        flag = stage.get("provenance", {}).get("training_accepted", True)
    return bool(flag)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--platform", default=platforms.DEFAULT_PLATFORM, choices=sorted(platforms.PLATFORMS)
    )
    ap.add_argument("--run", required=True, help="g1 run dir")
    ap.add_argument("--raw-root", required=True, help="the platform's raw demos (see above)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()

    spec = platforms.get(args.platform)
    out = Path(args.output)
    (out / "steer").mkdir(parents=True, exist_ok=True)
    records = [
        r for r in stage_records(args.run) if not args.tasks or r["stage"]["task"] in args.tasks
    ]
    rejected = [r["stage"]["id"] for r in records if not accepted(r)]
    records = [r for r in records if accepted(r)]
    lengths = {}
    for r in records:
        where = spec.locate(args.raw_root, r["stage"])
        if where not in lengths:
            with h5py.File(where[0], "r") as f:
                lengths[where] = spec.length(f[where[1]] if where[1] else f)

    def one(r):
        """Row of one stage (or a skip reason); copies its steer files. Bound by the annotation
        store's latency, so stages run in parallel threads."""
        stage = r["stage"]
        task, episode = stage["task"], stage["episode"]
        episode = int(episode) if str(episode).isdigit() else episode  # robotwin: index number
        path, group = spec.locate(args.raw_root, stage)
        start, end = int(stage["start"]), min(int(stage["end"]), lengths[(path, group)])
        steer = Path(r["steer"])
        # L_rich, else the stage instruction (robodojo's offline annotation has no command files)
        lrich_path = steer / "L_rich.json"
        lrich = json.loads(lrich_path.read_text())["command"] if lrich_path.exists() else None
        text = (lrich or {}).get("text", {}).get("content") or stage.get("instruction")
        if end - start < 2 or not text:
            return None, (stage["id"], "too_short" if end - start < 2 else "no_text")
        target = out / "steer" / stage["id"]
        target.mkdir(exist_ok=True)
        for name in STEER_FILES:
            if (steer / name).exists() and not (target / name).exists():
                shutil.copyfile(steer / name, target / name)
        row = dict(
            id=stage["id"],
            task=task,
            episode=episode,
            start=start,
            end=end,
            hdf5=str(path),
            group=group,
            text=text,
            stage=stage["stage"],
            object_label=stage.get("object_label"),
            destination_label=stage.get("destination_label"),
            instruction=stage.get("instruction") or "",
        )
        return row, None

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(one, records))
    rows = [row for row, _ in results if row is not None]
    skipped = [skip for _, skip in results if skip is not None]
    skipped += [(stage_id, "training_rejected") for stage_id in rejected]
    (out / "index.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))

    def ranges():
        lo = {k: np.inf for k in ("action", "state")}  # broadcast to each vector's width
        hi = {k: -np.inf for k in ("action", "state")}
        for path, group in sorted({(r["hdf5"], r["group"]) for r in rows}):
            with h5py.File(path, "r") as f:
                g = f[group] if group else f
                n = spec.length(g)
                x = {"state": spec.read_state(g, 0, n)}
                if not spec.action_is_next_state:
                    x["action"] = spec.read_action(g, 0, n)
            for k, v in x.items():
                lo[k], hi[k] = np.minimum(lo[k], v.min(0)), np.maximum(hi[k], v.max(0))
        return lo, hi

    lo, hi = ranges()
    if spec.action_is_next_state:
        save_stats(out / "normalization_stats.npy", spec, (lo["state"], hi["state"]))
    else:
        save_stats(
            out / "normalization_stats.npy",
            spec,
            (lo["action"], hi["action"]),
            (lo["state"], hi["state"]),
        )
    (out / "skipped.json").write_text(json.dumps(skipped, indent=1))
    episodes = len({(r["hdf5"], r["group"]) for r in rows})
    print(
        f"{spec.name}: {len(rows)} subtasks, {episodes} episodes, "
        f"{len({r['task'] for r in rows})} tasks; {len(skipped)} skipped"
    )


if __name__ == "__main__":
    main()
