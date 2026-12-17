"""Record the settled start state of each pour-chain Composition layout.

The native reset settles 300 CPU physics steps, and PhysX particles are not
deterministic there. This runs that reset once per (task, seed), settles a further
SETTLE_STEPS steps with nothing touched, and stores the particle positions (fluid
prim frame) and every Rigid object's world pose in env/layouts/<task>/<seed>.state.npz.
Each reset then ends on this file (``PourChainMixin.pin_reset_state``), so resets
are identical and already at rest. Development tool; run inside the Isaac env.
"""

import argparse
from pathlib import Path

import numpy as np

from platforms.robodojo.adapter import RoboDojoAdapter
from platforms.robodojo.variants.instruct.composition import build

SETTLE_STEPS = 500
OUT = Path(__file__).resolve().parents[1] / "env/layouts"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--task")
    args = ap.parse_args()
    adapter = RoboDojoAdapter()
    try:
        for entry in [e for e in build() if args.task in (None, e.task)]:
            for seed in args.seeds:
                path = OUT / entry.task / f"{seed}.state.npz"
                path.unlink(missing_ok=True)  # reset must not pin to an old file
                adapter.reset(entry, seed)
                env = adapter.env
                for _ in range(SETTLE_STEPS):
                    env.sim_step(render=False)
                lm = env.scene_manager.layout_manager
                fluid = lm.get_scene_object(0, lm.get_layout_records(0, "Fluid")[0]["inst_name"])
                data = {
                    "particles": np.array(
                        fluid.point_instancer.GetPositionsAttr().Get(), dtype=np.float32
                    )
                }
                for record in lm.get_layout_records(0, "Rigid"):
                    p, q = env.pose(record["label"])
                    data[f"pose:{record['label']}"] = np.r_[p, q]
                np.savez(path, **data)
                speeds = {
                    r["label"]: float(
                        np.linalg.norm(
                            np.asarray(lm.get_scene_object(0, r["inst_name"]).get_linear_velocity())
                        )
                    )
                    for r in lm.get_layout_records(0, "Rigid")
                }
                print("SETTLED", entry.task, seed, speeds, flush=True)
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
