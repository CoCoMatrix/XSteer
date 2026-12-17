"""Quick solver sweep: python platforms/maniskill3/tools/try_scenes.py [MS-XX-NN ...] [--seeds N]"""

from __future__ import annotations

import sys
import time
import traceback

from platforms.maniskill3.adapter import ManiSkill3Adapter
from platforms.maniskill3.scenes import SCENES
from platforms.maniskill3.tasks.solvers import solve
from xsteer.suite_builder import collect_entries

argv = sys.argv[1:]
seeds = 1
if "--seeds" in argv:
    i = argv.index("--seeds")
    seeds = int(argv[i + 1])
    del argv[i : i + 2]
args = argv
entries = [e for e in collect_entries("maniskill3")]
groups = args or list(SCENES)
adapter = ManiSkill3Adapter()
for g in groups:
    scene = SCENES[g]
    for e in [e for e in entries if e.task == scene.task]:
        other = [
            o for o in entries if o.counterfactual_group == e.counterfactual_group and o is not e
        ][0]
        for seed in range(seeds):
            t = time.time()
            try:
                adapter.reset(e, seed)
                ok = solve(adapter, e)
                cross = adapter.check_success(other)["success"]
                rub = adapter.check_success(e)["rubric"]
                bad = [k for k, v in rub.items() if not v]
                print(
                    f"{e.entry_id} s{seed} solved={ok} other={cross} t={adapter.monitor.t} "
                    f"{time.time() - t:.1f}s {bad} {getattr(adapter, 'solver_error', '')}",
                    flush=True,
                )
            except Exception:
                print(f"{e.entry_id} s{seed} ERROR {traceback.format_exc()[-600:]}", flush=True)
