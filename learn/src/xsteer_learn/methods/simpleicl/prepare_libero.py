"""openpi LIBERO (LeRobot v2.0, PNG frames in parquet) -> SimpleICL LeRobot v2.1 with mp4 videos.

Keys: observation.images.{image,wrist_image} (256x256, upright as in openpi), observation.state (8),
action (7), 10 fps. meta/conditions.json: K other episodes of the same task (agentview mp4).
usage: prepare_libero.py <openpi_libero_dir> <out_dir> [workers]
<openpi_libero_dir>: physical-intelligence/libero from the Hugging Face hub (LeRobot v2.0).
"""

import io
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 32
FPS, CHUNK, K = 10, 1000, 4
CAMS = {"image": "observation.images.image", "wrist_image": "observation.images.wrist_image"}


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return {
        "min": x.min(0).tolist(),
        "max": x.max(0).tolist(),
        "mean": x.mean(0).tolist(),
        "std": x.std(0).tolist(),
        "count": [len(x)],
        "q01": np.quantile(x, 0.01, axis=0).tolist(),
        "q99": np.quantile(x, 0.99, axis=0).tolist(),
    }


def encode(frames, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.mp4")
    with av.open(str(tmp), "w") as c:
        s = c.add_stream("libx264", rate=FPS)
        s.width, s.height, s.pix_fmt = 256, 256, "yuv420p"
        s.options = {"crf": "18", "g": "10"}
        for f in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    os.replace(tmp, path)


def one(src_file):
    t = pq.read_table(src_file).to_pydict()
    ep = int(t["episode_index"][0])
    n = len(t["frame_index"])
    chunk = ep // CHUNK
    for cam, key in CAMS.items():
        frames = [np.asarray(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in t[cam]]
        encode(frames, OUT / f"videos/chunk-{chunk:03d}/{key}/episode_{ep:06d}.mp4")
    out = pa.table(
        {
            "observation.state": pa.array(t["state"], pa.list_(pa.float32(), 8)),
            "action": pa.array(t["actions"], pa.list_(pa.float32(), 7)),
            "timestamp": pa.array(np.arange(n, dtype=np.float32) / FPS),
            "frame_index": pa.array(t["frame_index"], pa.int64()),
            "episode_index": pa.array(t["episode_index"], pa.int64()),
            "index": pa.array(t["index"], pa.int64()),
            "task_index": pa.array(t["task_index"], pa.int64()),
        }
    )
    p = OUT / f"data/chunk-{chunk:03d}/episode_{ep:06d}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out, p)
    return (
        ep,
        n,
        int(t["task_index"][0]),
        {"observation.state": stats(t["state"]), "action": stats(t["actions"])},
    )


if __name__ == "__main__":
    files = sorted(SRC.glob("data/chunk-*/episode_*.parquet"))
    tasks = {
        json.loads(l)["task_index"]: json.loads(l)["task"]
        for l in open(SRC / "meta/tasks.jsonl")
        if l.strip()
    }
    with ProcessPoolExecutor(WORKERS) as pool:
        res = sorted(pool.map(one, files, chunksize=4))
    (OUT / "meta").mkdir(parents=True, exist_ok=True)
    vid = {
        "dtype": "video",
        "shape": [256, 256, 3],
        "names": ["height", "width", "channel"],
        "info": {
            "video.height": 256,
            "video.width": 256,
            "video.codec": "h264",
            "video.pix_fmt": "yuv420p",
            "video.is_depth_map": False,
            "video.fps": FPS,
            "video.channels": 3,
            "has_audio": False,
        },
    }
    info = {
        "codebase_version": "v2.1",
        "robot_type": "panda",
        "total_episodes": len(res),
        "total_frames": sum(r[1] for r in res),
        "total_tasks": len(tasks),
        "total_videos": 2 * len(res),
        "total_chunks": max(r[0] for r in res) // CHUNK + 1,
        "chunks_size": CHUNK,
        "fps": FPS,
        "splits": {"train": f"0:{len(res)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            CAMS["image"]: vid,
            CAMS["wrist_image"]: vid,
            "observation.state": {"dtype": "float32", "shape": [8], "names": None},
            "action": {"dtype": "float32", "shape": [7], "names": None},
            **{
                k: {"dtype": d, "shape": [1], "names": None}
                for k, d in [
                    ("timestamp", "float32"),
                    ("frame_index", "int64"),
                    ("episode_index", "int64"),
                    ("index", "int64"),
                    ("task_index", "int64"),
                ]
            },
        },
    }
    (OUT / "meta/info.json").write_text(json.dumps(info, indent=2))
    (OUT / "meta/tasks.jsonl").write_text(
        "".join(json.dumps({"task_index": k, "task": v}) + "\n" for k, v in sorted(tasks.items()))
    )
    (OUT / "meta/episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": e, "tasks": [tasks[ti]], "length": n}) + "\n"
            for e, n, ti, _ in res
        )
    )
    (OUT / "meta/episodes_stats.jsonl").write_text(
        "".join(json.dumps({"episode_index": e, "stats": s}) + "\n" for e, _, _, s in res)
    )
    by_task = {}
    for e, _, ti, _ in res:
        by_task.setdefault(ti, []).append(e)
    rng, cond = random.Random(0), {}
    vpath = lambda e: str(
        OUT / f"videos/chunk-{e // CHUNK:03d}/{CAMS['image']}/episode_{e:06d}.mp4"
    )
    for ti, eps in by_task.items():
        for e in eps:
            others = [o for o in eps if o != e]
            cond[str(e)] = [vpath(o) for o in rng.sample(others, min(K, len(others)))]
    (OUT / "meta/conditions.json").write_text(json.dumps(cond))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from stats import _build_dataset_stats_from_episode_stats

    (OUT / "dataset_stats.json").write_text(
        json.dumps(_build_dataset_stats_from_episode_stats([s for *_, s in res]), indent=2)
    )
    print(
        "DONE",
        info["total_episodes"],
        info["total_frames"],
        len(tasks),
        "tasks; min eps/task",
        min(len(v) for v in by_task.values()),
    )
