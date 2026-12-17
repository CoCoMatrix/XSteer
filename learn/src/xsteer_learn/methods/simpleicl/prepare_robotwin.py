"""RoboTwin 2.0 aloha-agilex clean_50 (official HDF5) -> SimpleICL LeRobot v2.1 with mp4 videos.

Keys: observation.images.{cam_high,cam_left_wrist,cam_right_wrist} (320x240 JPEG decoded with PIL; colours
are correct RGB, checked), observation.state = joint_action/vector (14), action = next vector (last
repeated; SimpleICL's convention). One "seen" instruction per episode, drawn with a seeded RNG (as the
SimpleICL converter does). meta/conditions.json: head-camera videos of K other episodes of the task.
usage: prepare_robotwin.py <aloha-agilex_clean_50_dir> <out_dir> [workers]
<aloha-agilex_clean_50_dir>: the official RoboTwin 2.0 dataset, <task>/aloha_agilex/data/episode_*.hdf5.
"""

import io
import json
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 32
FPS, CHUNK, K = 25, 1000, 4
CAMS = {
    "head_camera": "observation.images.cam_high",
    "left_camera": "observation.images.cam_left_wrist",
    "right_camera": "observation.images.cam_right_wrist",
}
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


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
    h, w = frames[0].shape[:2]
    with av.open(str(tmp), "w") as c:
        s = c.add_stream("libx264", rate=FPS)
        s.width, s.height, s.pix_fmt = w, h, "yuv420p"
        s.options = {"crf": "18", "g": "25"}
        for f in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    os.replace(tmp, path)


def one(job):
    ep, task, f = job
    chunk = ep // CHUNK
    with h5py.File(f, "r") as h:
        vec = np.asarray(h["joint_action/vector"], dtype=np.float32)
        n = len(vec)
        for cam, key in CAMS.items():
            frames = [
                np.asarray(Image.open(io.BytesIO(bytes(b).rstrip(b"\0"))).convert("RGB"))
                for b in h[f"observation/{cam}/rgb"][:]
            ]
            encode(frames, OUT / f"videos/chunk-{chunk:03d}/{key}/episode_{ep:06d}.mp4")
    instr_file = Path(f).parent.parent / "instruction" / (Path(f).stem + ".json")
    seen = json.loads(instr_file.read_text())["seen"]
    instruction = random.Random(f"{task}/{Path(f).stem}").choice(seen).strip()
    action = np.concatenate([vec[1:], vec[-1:]], axis=0)
    return ep, n, task, instruction, vec, action


def main():
    jobs = []
    for task in sorted(os.listdir(SRC)):
        for f in sorted((SRC / task / "aloha_agilex/data").glob("episode_*.hdf5")):
            jobs.append((len(jobs), task, str(f)))
    with ProcessPoolExecutor(WORKERS) as pool:
        res = sorted(pool.map(one, jobs, chunksize=2), key=lambda r: r[0])
    tasks = {}
    for ep, n, task, instr, vec, action in res:
        ti = tasks.setdefault(instr, len(tasks))
        chunk = ep // CHUNK
        t = pa.table(
            {
                "observation.state": pa.array(vec.tolist(), pa.list_(pa.float32(), 14)),
                "action": pa.array(action.tolist(), pa.list_(pa.float32(), 14)),
                "timestamp": pa.array(np.arange(n, dtype=np.float32) / FPS),
                "frame_index": pa.array(np.arange(n), pa.int64()),
                "episode_index": pa.array(np.full(n, ep), pa.int64()),
                "index": pa.array(np.arange(n), pa.int64()),
                "task_index": pa.array(np.full(n, ti), pa.int64()),
            }
        )
        p = OUT / f"data/chunk-{chunk:03d}/episode_{ep:06d}.parquet"
        p.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(t, p)
    off = 0
    for ep, n, *_ in res:  # global frame index
        p = OUT / f"data/chunk-{ep // CHUNK:03d}/episode_{ep:06d}.parquet"
        t = pq.read_table(p)
        t = t.set_column(
            t.schema.get_field_index("index"),
            "index",
            pa.array(np.arange(off, off + n), pa.int64()),
        )
        pq.write_table(t, p)
        off += n
    (OUT / "meta").mkdir(parents=True, exist_ok=True)
    vid = {
        "dtype": "video",
        "shape": [240, 320, 3],
        "names": ["height", "width", "channel"],
        "info": {
            "video.height": 240,
            "video.width": 320,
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
        "robot_type": "aloha-agilex",
        "total_episodes": len(res),
        "total_frames": off,
        "total_tasks": len(tasks),
        "total_videos": 3 * len(res),
        "total_chunks": (len(res) - 1) // CHUNK + 1,
        "chunks_size": CHUNK,
        "fps": FPS,
        "splits": {"train": f"0:{len(res)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            **{k: vid for k in CAMS.values()},
            "observation.state": {"dtype": "float32", "shape": [14], "names": None},
            "action": {"dtype": "float32", "shape": [14], "names": None},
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
        "".join(json.dumps({"task_index": i, "task": t}) + "\n" for t, i in tasks.items())
    )
    (OUT / "meta/episodes.jsonl").write_text(
        "".join(
            json.dumps({"episode_index": ep, "tasks": [instr], "length": n}) + "\n"
            for ep, n, task, instr, *_ in res
        )
    )
    st = [{"observation.state": stats(vec), "action": stats(action)} for *_, vec, action in res]
    (OUT / "meta/episodes_stats.jsonl").write_text(
        "".join(json.dumps({"episode_index": r[0], "stats": s}) + "\n" for r, s in zip(res, st))
    )
    by_task = {}
    for ep, n, task, *_ in res:
        by_task.setdefault(task, []).append(ep)
    rng, cond = random.Random(0), {}
    vp = lambda e: str(
        OUT / f"videos/chunk-{e // CHUNK:03d}/{CAMS['head_camera']}/episode_{e:06d}.mp4"
    )
    for task, eps in by_task.items():
        for e in eps:
            cond[str(e)] = [
                vp(o) for o in rng.sample([o for o in eps if o != e], min(K, len(eps) - 1))
            ]
    (OUT / "meta/conditions.json").write_text(json.dumps(cond))
    from stats import _build_dataset_stats_from_episode_stats

    (OUT / "dataset_stats.json").write_text(
        json.dumps(_build_dataset_stats_from_episode_stats(st), indent=2)
    )
    print(
        "DONE",
        len(res),
        "episodes",
        off,
        "frames",
        len(by_task),
        "tasks",
        len(tasks),
        "instructions",
    )


if __name__ == "__main__":
    main()
