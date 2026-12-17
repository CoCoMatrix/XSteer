"""Dump per-task scene facts (free bodies, task objects, nearby fixtures) to JSON."""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import numpy as np  # noqa: E402

from platforms.humanoiddojo import runtime  # noqa: E402

runtime.setup_paths()
import mujoco as mj  # noqa: E402
from native_worker import load_environment  # noqa: E402
from outcome_physics import BASES, TOPS  # noqa: E402

out = {}
tasks = sys.argv[2:] or sorted(runtime.public_to_internal())
for pub in tasks:
    internal = runtime.public_to_internal()[pub]
    asset = runtime.assets()[internal]
    env = load_environment(json.loads(json.dumps(asset)))
    m, d = env.model, env.data
    from humanoidbench.layout import snapshot_model

    env._layout_base = snapshot_model(m)
    env.reset()
    mj.mj_forward(m, d)
    spawn = env.task.get("robot_spawn") or {}
    rxy = np.array(spawn.get("xy", [0, 0]))
    free = []
    for j in range(m.njnt):
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_FREE:
            b = int(m.jnt_bodyid[j])
            n = m.body(b).name
            if n.startswith("g1_"):
                continue
            p = d.xpos[b]
            free.append(
                dict(
                    body=n,
                    pos=np.round(p, 3).tolist(),
                    dist=round(float(np.linalg.norm(p[:2] - rxy)), 2),
                    mass=round(float(m.body_subtreemass[b]), 3),
                )
            )
    hinges = []
    for j in range(m.njnt):
        if m.jnt_type[j] in (mj.mjtJoint.mjJNT_HINGE, mj.mjtJoint.mjJNT_SLIDE):
            b = int(m.jnt_bodyid[j])
            n = m.body(b).name
            if n.startswith("g1_"):
                continue
            hinges.append(
                dict(
                    joint=m.joint(j).name,
                    body=n,
                    dist=round(float(np.linalg.norm(d.xpos[b][:2] - rxy)), 2),
                )
            )
    fixtures = {}
    for name, g in {**TOPS, **BASES}.items():
        gid = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, g)
        if gid >= 0:
            fixtures[name] = dict(
                geom=g,
                pos=np.round(d.geom_xpos[gid], 3).tolist(),
                dist=round(float(np.linalg.norm(d.geom_xpos[gid][:2] - rxy)), 2),
            )
    out[pub] = dict(
        internal=internal,
        scene=asset["scene"],
        prompt=asset["prompt"],
        objects=env.task.get("objects"),
        spawn=spawn,
        free=sorted(free, key=lambda r: r["dist"]),
        hinges=sorted(hinges, key=lambda r: r["dist"]),
        fixtures=fixtures,
        goals=env.task.get("goals", {}),
        candidates=env.task.get("scoring_candidates"),
    )
    env.close()
    print(pub, len(free), flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=str))
