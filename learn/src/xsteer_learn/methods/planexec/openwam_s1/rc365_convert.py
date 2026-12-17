"""RoboCasa365 LeRobot (v2.1, with the center camera) -> per-task HDF5 cache the OpenWAM S1 reads.

    python -m xsteer_learn.methods.planexec.openwam_s1.rc365_convert \
        --lerobot <robocasa365-lerobot-center-20261130/v1.0> --run <robocasa365-g1 run> \
        --output <cache dir>

Only episodes some g1 stage uses are written (a stage's provenance.registry_key names its
LeRobot dir, provenance.episode_index the episode). Per task <output>/<task>.hdf5, group
"<date>/episode_<index:06d>":
    state16, action12   the LeRobot observation.state / action rows (float64)
    state19, action15   upstream OpenWAM's compact vectors (platforms.rc365_state19 /
                        rc365_action15, equal to OpenWAM/RoboCasa365 on HF)
    attrs               lerobot_root, episode_index, chunks_size: where training decodes the
                        four camera videos (platforms.rc365_video_path), and "done"
No frames are copied: 29M rows x 4 cameras as JPEG would take 1-2 TB, and decoding a training
window from the 256x256 H.264 videos costs ~70 ms per camera (as upstream reads them).
Every episode's four videos are checked to hold exactly its rows. Re-running skips finished
episodes.
"""

from __future__ import annotations

import argparse
import ast
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .platforms import _RC365_VIDEO, rc365_action15, rc365_state19


def used_episodes(run) -> dict[str, dict[str, set[int]]]:
    """{task: {LeRobot dir relative to the release root: {episode index}}} of a g1 run."""
    rows = json.loads((Path(run) / "manifest.json").read_text())["stages"]
    out: dict = defaultdict(lambda: defaultdict(set))
    for r in rows:
        p = r["provenance"]
        p = ast.literal_eval(p) if isinstance(p, str) else p
        rel = str(Path(p["registry_key"]).with_suffix(""))  # pretrain/<kind>/<task>/<date>/lerobot
        out[r["task"]][rel].add(int(p["episode_index"]))
    return out


def _video_frames(path) -> int:
    import av

    with av.open(str(path)) as c:
        n = c.streams.video[0].frames
        if n:
            return n
        return sum(1 for _ in c.demux(c.streams.video[0]) if _.size)


def convert_task(task, dirs, lerobot, output) -> str:
    import h5py
    import pyarrow.parquet as pq

    path = Path(output) / f"{task}.hdf5"
    written = 0
    with h5py.File(path, "a") as f:
        for rel, episodes in sorted(dirs.items()):
            root = Path(lerobot) / rel
            info = json.loads((root / "meta" / "info.json").read_text())
            chunk = int(info["chunks_size"])
            date = Path(rel).parent.name
            for ep in sorted(episodes):
                g = f.require_group(f"{date}/episode_{ep:06d}")
                if g.attrs.get("done"):
                    continue
                table = pq.read_table(
                    root / info["data_path"].format(episode_chunk=ep // chunk, episode_index=ep),
                    columns=["observation.state", "action"],
                ).to_pandas()
                state = np.stack(table["observation.state"]).astype(np.float64)
                action = np.stack(table["action"]).astype(np.float64)
                for key in _RC365_VIDEO.values():
                    mp4 = root / info["video_path"].format(
                        episode_chunk=ep // chunk, video_key=key, episode_index=ep
                    )
                    n = _video_frames(mp4)
                    if n != len(state):
                        raise ValueError(
                            f"{rel} episode {ep}: {key} has {n} frames, {len(state)} rows"
                        )
                for key in list(g):
                    del g[key]
                g.create_dataset("state16", data=state)
                g.create_dataset("action12", data=action)
                g.create_dataset("state19", data=rc365_state19(state))
                g.create_dataset("action15", data=rc365_action15(action))
                g.attrs["lerobot_root"] = str(root)
                g.attrs["episode_index"] = ep
                g.attrs["chunks_size"] = chunk
                g.attrs["done"] = True
                written += 1
    return f"{task}: {written} episodes written"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lerobot", required=True, help="release root holding pretrain/")
    ap.add_argument("--run", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--workers", type=int, default=32)
    args = ap.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    used = used_episodes(args.run)
    tasks = [t for t in sorted(used) if not args.tasks or t in args.tasks]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                convert_task, t, {d: set(e) for d, e in used[t].items()}, args.lerobot, args.output
            )
            for t in tasks
        ]
        for fut in futures:
            print(fut.result(), flush=True)


if __name__ == "__main__":
    main()
