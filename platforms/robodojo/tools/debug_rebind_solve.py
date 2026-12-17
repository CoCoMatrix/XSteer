"""Step-by-step fixture debugging for one Rebind entry (development aid, not evidence)."""

import argparse
import faulthandler
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from platforms.robodojo.adapter import RoboDojoAdapter
from platforms.robodojo.variants.instruct.rebind import build


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--entry", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    faulthandler.enable(file=sys.stdout, all_threads=False)
    entry = next(e for e in build() if e.entry_id == a.entry)
    adapter = RoboDojoAdapter()
    try:
        adapter.reset(entry, a.seed)
        env = adapter.env
        print(
            "DBG reset ok", json.dumps(adapter.check_success(entry), default=str)[:600], flush=True
        )
        module = __import__("importlib").import_module(f"task.RoboDojo.tasks.{entry.task}")
        steps = getattr(module, "FIXTURE_STEPS", None)
        order = getattr(module, "ORDERS", {}).get(getattr(env, "step_order", None))
        if steps and order:
            from platforms.robodojo.tasks._rebind_scene import settle

            for name in order:
                print("DBG step", name, flush=True)
                steps[name](adapter)
                print("DBG set done", name, flush=True)
                settle(adapter, 0.8)
                state = env._milestones()
                print(
                    "DBG after",
                    name,
                    sorted(state),
                    json.dumps(adapter.check_success(entry), default=str)[:800],
                    flush=True,
                )
                for label in ("laptop", "headset"):
                    pp, q = env._pose(label)
                    print(
                        "DBG pose",
                        label,
                        np.round(pp, 4).tolist(),
                        np.round(q, 4).tolist(),
                        flush=True,
                    )
                Image.fromarray(adapter.frame()).save(a.output / f"{name}.png")
        else:
            module.solve(adapter, entry)
            print(
                "DBG solved",
                json.dumps(adapter.check_success(entry), default=str)[:800],
                flush=True,
            )
            Image.fromarray(adapter.frame()).save(a.output / "final.png")
    except BaseException:
        import traceback

        print("DBG EXCEPTION", traceback.format_exc(), flush=True)
        raise
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
