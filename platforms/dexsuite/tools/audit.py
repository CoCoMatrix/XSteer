"""Audit the success checks of every DexSuite scene and save key observation frames.

For one seed and the first embodiment of each scene this checks, beyond check_task:
  prior    doing what training does (Scene.prior) fails every condition
  partial  stopping after the first step of a multi-step condition fails it
and, for every condition, records the front and wrist images at reset, after each solved step,
and at the end, with the rubric at each point.

    python platforms/dexsuite/tools/audit.py <output dir> [DS-XX-NN ...]
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from platforms.dexsuite.adapter import DexSuiteAdapter
from platforms.dexsuite.scenes import SCENES
from platforms.dexsuite.tasks.solvers import _do, _settle, settle_until_rest
from xsteer.suite_builder import collect_entries

SEED = 0
TILE = 224


def _frames(adapter) -> tuple[np.ndarray, np.ndarray]:
    obs = adapter._policy_obs()
    return obs["front_rgb"], obs["wrist_rgb"]


def _sheet(rows, path: Path, title: str) -> None:
    """rows: list of (label, [(caption, front, wrist), ...])."""
    font = ImageFont.load_default(size=14)
    cols = max(len(frames) for _, frames in rows)
    width = 140 + cols * (TILE + 8)
    height = 30 + len(rows) * (2 * TILE + 44)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 8), title, fill="black", font=font)
    y = 30
    for label, frames in rows:
        draw.text((8, y + TILE), label, fill="black", font=font)
        for i, (caption, front, wrist) in enumerate(frames):
            x = 140 + i * (TILE + 8)
            draw.text((x, y), caption[:30], fill="black", font=font)
            sheet.paste(Image.fromarray(front), (x, y + 18))
            sheet.paste(Image.fromarray(wrist), (x, y + 18 + TILE + 4))
        y += 2 * TILE + 44
    sheet.save(path, quality=90)


def audit_scene(adapter, scene, entries, out: Path) -> dict:
    gripper = scene.embodiments[0]
    by_cond = {
        e.task_kwargs["condition"]: e
        for e in entries
        if e.task == scene.task and e.task_kwargs["gripper"] == gripper
    }
    report = {
        "group": scene.group,
        "split": scene.split,
        "embodiment": gripper,
        "seed": SEED,
        "conditions": {},
        "checks": {},
    }
    rows = []
    for name, entry in by_cond.items():
        cond = scene.conditions[name]
        adapter.reset(entry, SEED)
        frames = [("reset", *_frames(adapter))]
        steps = []
        for i, step in enumerate(cond.steps):
            _do(adapter, step, scene.waypoints.get(name, {}))
            rubric = adapter.check_success(entry)
            steps.append({"step": step.key, "success_after": rubric["success"]})
            frames.append((f"after {step.kind} {step.obj}", *_frames(adapter)))
            if i == 0 and len(cond.steps) > 1:
                report["checks"][f"partial_{name}_fails"] = not rubric["success"]
        settle_until_rest(adapter, cond)
        final = adapter.check_success(entry)
        frames.append(("final " + ("OK" if final["success"] else "FAIL"), *_frames(adapter)))
        report["conditions"][name] = {
            "entry": entry.entry_id,
            "instruction": cond.instruction,
            "steps": steps,
            "final": final,
        }
        rows.append((f"{name}: {cond.instruction[:60]}", frames))
        report["checks"][f"solve_{name}"] = bool(final["success"])
    if scene.prior:
        entry = next(iter(by_cond.values()))
        adapter.reset(entry, SEED)
        for step in scene.prior:
            _do(adapter, step, {})
        _settle(adapter, 5)
        prior_rubrics = {n: adapter.check_success(e) for n, e in by_cond.items()}
        report["prior"] = {n: r["rubric"] for n, r in prior_rubrics.items()}
        report["checks"]["prior_fails_all"] = not any(r["success"] for r in prior_rubrics.values())
        rows.append(("prior (training habit)", [("after prior", *_frames(adapter))]))
    _sheet(rows, out / f"{scene.group}.jpg", f"{scene.group} {scene.split} {scene.base_task}")
    return report


def main() -> int:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    groups = sys.argv[2:] or list(SCENES)
    entries = collect_entries("dexsuite")
    adapter = DexSuiteAdapter()
    reports, bad = [], 0
    for group in groups:
        try:
            report = audit_scene(adapter, SCENES[group], entries, out)
        except Exception:
            report = {"group": group, "error": traceback.format_exc()}
        ok = "error" not in report and all(report["checks"].values())
        bad += not ok
        print(group, "OK" if ok else "FAIL", report.get("checks", report.get("error")), flush=True)
        reports.append(report)
        (out / "audit.json").write_text(json.dumps(reports, indent=1, default=str))
    return int(bool(bad))


if __name__ == "__main__":
    sys.exit(main())
