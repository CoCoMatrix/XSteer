"""Convert downloaded 50 Hz Main parquet episodes to one npz per task (state, action, ep index)."""

import glob
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq

W = sys.argv[1]
out = f"{W}/data/npz"
os.makedirs(out, exist_ok=True)
for d in sorted(glob.glob(f"{W}/data/dataset/Humanoid-Main%20/*/*/50hz")):
    task = d.split("/")[-2]
    files = sorted(glob.glob(f"{d}/data/chunk-000/*.parquet"))
    target = f"{out}/{task}.npz"
    if len(files) < 50 or os.path.exists(target):
        continue
    eps = {}
    for f in files:
        t = pq.read_table(f, columns=["observation.state", "action", "episode_index"]).to_pydict()
        i = t["episode_index"][0]
        eps[f"state_{i:02d}"] = np.asarray(t["observation.state"], np.float32)
        eps[f"action_{i:02d}"] = np.asarray(t["action"], np.float32)
    task_text = open(f"{d}/meta/tasks.jsonl").read().strip()
    np.savez_compressed(target, instruction=json.loads(task_text.splitlines()[0])["task"], **eps)
    print(task, len(files), flush=True)
