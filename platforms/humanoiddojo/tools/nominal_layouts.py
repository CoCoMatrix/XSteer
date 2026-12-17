"""Write layouts.json: nominal (seed -1) object and receptacle centres for the Motion scenes."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from platforms.humanoiddojo.scenes import MOTION  # noqa: E402
from platforms.humanoiddojo.sim import DojoSim  # noqa: E402
from platforms.humanoiddojo.tasks.monitor import Geometry  # noqa: E402


def main():
    sim = DojoSim(renderer="mujoco")
    out = {}
    for mother in sorted({m for m, _, _ in MOTION}):
        sim.reset(mother, seed=-1)
        geo = Geometry(sim)
        row = {
            "objects": {},
            "receptacles": {},
            "spawn_yaw": float((sim.env.task.get("robot_spawn") or {}).get("yaw", 0.0)),
        }
        for m, obj, dest in MOTION:
            if m != mother:
                continue
            row["objects"][obj] = geo.com(obj).tolist()
            centre, _, top = geo.footprint(dest)
            row["receptacles"][dest] = [*centre.tolist(), top]
        out[mother] = row
        print(mother, row, flush=True)
    sim.close()
    path = Path(__file__).resolve().parents[1] / "layouts.json"
    path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
