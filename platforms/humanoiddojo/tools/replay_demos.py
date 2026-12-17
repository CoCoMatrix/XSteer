"""Open-loop replay of official HumanoidDojo Main demos through MuJoCo + SONIC.

The public dataset stores no initial scene state, spawn pose or randomization seed (only
observation.state, action and video), and frame 0 is mid-session (legs straight, arms raised).
So each demo is replayed from a seeded native spatial reset (seed = episode index) after the
standard SONIC standing settle, feeding the recorded 50 Hz 78-D actions unchanged. The native
outcome monitor scores every physics step; the run stops at SUCCESS or after the demo ends
plus a 2 s hold.

usage: replay_demos.py OUT.jsonl TASK [TASK ...] [--episodes 0-49] [--workers 14] [--seed-offset 0]
Needs data/npz/<TASK>.npz (scripts/parquet2npz.py).
"""

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def run_one(job):
    task, ep, seed = job
    import numpy as np

    from platforms.humanoiddojo import runtime
    from platforms.humanoiddojo.sim import DojoSim

    z = np.load(runtime.HOME / f"data/npz/{task}.npz")
    actions = z[f"action_{ep:02d}"]
    t0 = time.time()
    row = dict(task=task, episode=ep, seed=seed, demo_steps=int(len(actions)))
    sim = DojoSim(renderer="mujoco")
    try:
        sim.reset(task, seed=seed)
        fell_at = None
        for i, a in enumerate(actions):
            sim.step(a)
            if fell_at is None and sim.fallen():
                fell_at = i
            if sim.native_success:
                break
        if not sim.native_success:
            for _ in range(100):
                sim.step(actions[-1])
                if sim.native_success:
                    break
        res = sim.monitor.result
        row.update(
            status=sim.native_status,
            success=sim.native_success,
            success_step=sim.native_success_at,
            fell_at=fell_at,
            reasons=res.get("reasons"),
            wall_s=round(time.time() - t0, 1),
        )
    except Exception as e:
        row.update(
            status="ERROR",
            success=False,
            error=f"{type(e).__name__}: {e}",
            trace=traceback.format_exc()[-800:],
        )
    finally:
        sim.close()
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("tasks", nargs="+")
    p.add_argument("--episodes", default="0-49")
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--nominal", action="store_true", help="replay from the authored nominal layout")
    a = p.parse_args()
    lo, hi = map(int, a.episodes.split("-"))
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            done.add((r["task"], r["episode"], r["seed"]))
    jobs = [
        (t, e, -1 if a.nominal else e + a.seed_offset)
        for t in a.tasks
        for e in range(lo, hi + 1)
        if (t, e, -1 if a.nominal else e + a.seed_offset) not in done
    ]
    with ProcessPoolExecutor(a.workers) as ex, open(a.out, "a") as f:
        for row in ex.map(run_one, jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(
                row["task"],
                row["episode"],
                row["status"],
                row.get("success_step"),
                row.get("wall_s"),
                flush=True,
            )


if __name__ == "__main__":
    main()
