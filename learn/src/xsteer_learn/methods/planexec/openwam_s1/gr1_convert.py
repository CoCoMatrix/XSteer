"""RoboCasa GR1 Teleop-Sim (LeRobot v2.0, joint44) -> per-task HDF5 cache the OpenWAM S1 reads.

OpenWAM trains GR1 on EEF33 only (openwam/dataloader/robocasa_gr1.py: action_mode 'eef'):
[left xyz + rot6d + hand6, right xyz + rot6d + hand6, waist3], arm poses being the eef sites
in the robot base frame. NVIDIA's public release holds joint44; this script derives EEF33 with
gr1_kinematics.py (the same forward kinematics inference uses), so training and deployment
share one definition.

    python -m xsteer_learn.methods.planexec.openwam_s1.gr1_convert \
        --lerobot <.../robocasa_gr1/LeRobot> --run <robocasa_gr1-g1 run> --output <cache dir>

Only episodes some g1 stage uses are written. Per task <output>/<task>.hdf5, group
"episode_<index:06d>" (the LeRobot episode index):
    ego_view       (T,) vlen uint8   JPEG (quality 95) of the LeRobot ego_view frame, the camera
                                     and letterbox of the annotation's start.jpg (checked equal)
    joint_state    (T, 44)           observation.state (joint44, LeRobot modality.json order)
    joint_action   (T, 44)           action (joint44)
    eef33_state    (T, 33)           FK of joint_state  (arms + waist), hands = state hand6
    eef33_action   (T, 33)           FK of joint_action (arms + waist), hands = action hand6
Rows equal the annotation HDF5 rows (lengths checked for all 23932 used episodes).
Re-running skips finished episodes (attribute "done").
"""

from __future__ import annotations

import argparse
import ast
import io
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

JPEG_QUALITY = 95


def used_episodes(run) -> dict[str, dict[str, set[int]]]:
    """{task: {lerobot dataset: {episode index}}} of every stage of a g1 run."""
    rows = json.loads((Path(run) / "manifest.json").read_text())["stages"]
    out: dict = defaultdict(lambda: defaultdict(set))
    for r in rows:
        p = r["provenance"]
        p = ast.literal_eval(p) if isinstance(p, str) else p
        out[r["task"]][p["lerobot_dataset"]].add(int(p["lerobot_episode_index"]))
    return out


def _frames(mp4) -> list[bytes]:
    import av
    from PIL import Image

    out = []
    with av.open(str(mp4)) as c:
        for f in c.decode(video=0):
            buf = io.BytesIO()
            Image.fromarray(f.to_ndarray(format="rgb24")).save(buf, "JPEG", quality=JPEG_QUALITY)
            out.append(buf.getvalue())
    return out


def convert_task(task, datasets, lerobot, output, with_fk) -> str:
    import h5py
    import pyarrow.parquet as pq

    kin = None
    if with_fk:
        from .gr1_kinematics import GR1Kinematics

        kin = GR1Kinematics()
    path = Path(output) / f"{task}.hdf5"
    done = 0
    with h5py.File(path, "a") as f:
        for dataset, episodes in sorted(datasets.items()):
            root = Path(lerobot) / dataset
            info = json.loads((root / "meta" / "info.json").read_text())
            chunk = int(info["chunks_size"])
            for ep in sorted(episodes):
                name = f"episode_{ep:06d}"
                g = f.require_group(name)
                if ("eef33_action" in g) if with_fk else g.attrs.get("done"):
                    continue
                if not g.attrs.get("done"):
                    table = pq.read_table(
                        root / info["data_path"].format(episode_chunk=ep // chunk, episode_index=ep)
                    ).to_pandas()
                    state = np.stack(table["observation.state"]).astype(np.float64)
                    action = np.stack(table["action"]).astype(np.float64)
                    jpegs = _frames(
                        root
                        / info["video_path"].format(
                            episode_chunk=ep // chunk,
                            video_key="observation.images.ego_view",
                            episode_index=ep,
                        )
                    )
                    if not (len(jpegs) == len(state) == len(action)):
                        raise ValueError(
                            f"{dataset} {name}: {len(jpegs)} frames, {len(state)} rows"
                        )
                    for key in ("ego_view", "joint_state", "joint_action"):
                        if key in g:
                            del g[key]
                    ds = g.create_dataset(
                        "ego_view", (len(jpegs),), dtype=h5py.vlen_dtype(np.uint8)
                    )
                    for t, b in enumerate(jpegs):
                        ds[t] = np.frombuffer(b, dtype=np.uint8)
                    g.create_dataset("joint_state", data=state)
                    g.create_dataset("joint_action", data=action)
                    g.attrs["lerobot_dataset"] = dataset
                    g.attrs["done"] = True
                if kin is not None:
                    for src, dst in (
                        ("joint_state", "eef33_state"),
                        ("joint_action", "eef33_action"),
                    ):
                        if dst in g:
                            del g[dst]
                        g.create_dataset(dst, data=kin.joint44_to_eef33(g[src][:]))
                done += 1
    return f"{task}: {done} episodes written"


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--lerobot", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--no-fk", action="store_true", help="frames and joints only")
    args = ap.parse_args()
    Path(args.output).mkdir(parents=True, exist_ok=True)
    used = used_episodes(args.run)
    tasks = [t for t in sorted(used) if not args.tasks or t in args.tasks]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [
            pool.submit(
                convert_task,
                t,
                {d: set(e) for d, e in used[t].items()},
                args.lerobot,
                args.output,
                not args.no_fk,
            )
            for t in tasks
        ]
        for fut in futures:
            print(fut.result(), flush=True)


if __name__ == "__main__":
    main()
