"""RoboCasa365 v1.0 target (50 official LeRobot v2.1 datasets) -> SimpleICL overlays.

Each overlay <out>/<Task>/ symlinks the official data/ and videos/, copies meta/, and adds meta/conditions.json
(K other episodes of the same task, robot0_agentview_left mp4). One dataset_stats.json over all 50.
usage: prepare_robocasa365.py <robocasa_v1.0_target_dir> <out_dir> [--copy]
<robocasa_v1.0_target_dir>: the official RoboCasa365 v1.0 target datasets (*/*/*/lerobot).
With --copy, data/ and videos/ are copied instead of symlinked, and conditions point at the copies.
"""

import json
import os
import random
import shutil
import sys
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if a != "--copy"]
ROOT, OUT = Path(ARGS[0]), Path(ARGS[1])
K = 4
COPY = "--copy" in sys.argv
from concurrent.futures import ThreadPoolExecutor

CAM = "observation.images.robot0_agentview_left"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import _build_dataset_stats_from_episode_stats

if COPY:

    def _copy(src):
        d = OUT / src.parent.parent.name
        for sub in ("data", "videos"):
            if not (d / sub / ".done").exists():
                shutil.rmtree(d / sub, ignore_errors=True)
                shutil.copytree(src / sub, d / sub)
                (d / sub / ".done").touch()
        return d.name

    with ThreadPoolExecutor(16) as pool:
        for name in pool.map(_copy, sorted(ROOT.glob("*/*/*/lerobot"))):
            print("copied", name, flush=True)
rng, all_stats, dirs, n_eps = random.Random(0), [], [], 0
for src in sorted(ROOT.glob("*/*/*/lerobot")):
    task = src.parent.parent.name
    d = OUT / task
    shutil.rmtree(d / "meta", ignore_errors=True)
    if not COPY:
        if d.exists():
            shutil.rmtree(d)
        for sub in ("data", "videos"):
            os.symlink(src / sub, d / sub)
    (d / "meta").mkdir(parents=True)
    for f in (src / "meta").iterdir():
        shutil.copy2(f, d / "meta" / f.name)
    info = json.loads((src / "meta/info.json").read_text())
    eps = [json.loads(l)["episode_index"] for l in open(src / "meta/episodes.jsonl") if l.strip()]
    vbase = d if COPY else src
    vp = lambda e: str(
        vbase
        / info["video_path"].format(
            episode_chunk=e // info["chunks_size"], video_key=CAM, episode_index=e
        )
    )
    cond = {
        str(e): [vp(o) for o in rng.sample([o for o in eps if o != e], min(K, len(eps) - 1))]
        for e in eps
    }
    (d / "meta/conditions.json").write_text(json.dumps(cond))
    for l in open(src / "meta/episodes_stats.jsonl"):
        if l.strip():
            s = json.loads(l)["stats"]
            all_stats.append({k: s[k] for k in ("observation.state", "action")})
    dirs.append(str(d))
    n_eps += len(eps)
(OUT / "dataset_stats.json").write_text(
    json.dumps(_build_dataset_stats_from_episode_stats(all_stats), indent=2)
)
(OUT / "dataset_dirs.json").write_text(json.dumps(dirs, indent=1))
print("DONE", len(dirs), "tasks", n_eps, "episodes")
