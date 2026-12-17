"""instruction -> demo video for every LIBERO suite entry with eval seeds.

The demo is the first (lowest-index) episode of the entry's base task in the SimpleICL LIBERO training
set (openpi LIBERO). base_task ids carry an optional SCENE prefix; the rest, with underscores as spaces,
is the openpi task string.
usage: build_demos.py <suite.json> <libero_dataset_dir> <out.json>
"""

import json
import re
import sys
from pathlib import Path

suite, ds, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
first = {}
for l in open(ds / "meta/episodes.jsonl"):
    if l.strip():
        e = json.loads(l)
        t = e["tasks"][0].strip().lower()
        first.setdefault(t, e["episode_index"])
info = json.loads((ds / "meta/info.json").read_text())
demos, rows = {}, []
for e in json.load(open(suite))["entries"]:
    if not e.get("eval_seeds"):
        continue
    task = re.sub(r"^[A-Z_]+SCENE\d+_", "", e["base_task"]).replace("_", " ").strip().lower()
    if task not in first:
        raise SystemExit(f"no training task for {e['entry_id']}: {e['base_task']!r} -> {task!r}")
    ep = first[task]
    path = str(
        ds
        / info["video_path"].format(
            episode_chunk=ep // info["chunks_size"],
            video_key="observation.images.image",
            episode_index=ep,
        )
    )
    if demos.get(e["instruction"], path) != path:
        raise SystemExit(f"instruction maps to two demos: {e['instruction']!r}")
    demos[e["instruction"]] = path
    rows.append(
        {
            "entry_id": e["entry_id"],
            "split": e["split"],
            "base_task": e["base_task"],
            "demo_episode": ep,
            "instruction": e["instruction"],
        }
    )
json.dump({"demos": demos, "entries": rows}, open(out, "w"), indent=1)
print(
    len(rows),
    "entries,",
    len(demos),
    "instructions,",
    len({r["demo_episode"] for r in rows}),
    "demo episodes",
)
