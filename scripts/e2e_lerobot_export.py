"""Pack recorded e2e replays (scripts/e2e_replay_commands.py record) into a LeRobot v3.0 dataset.

    python scripts/e2e_lerobot_export.py \
        --raw <raw root>/robotwin --out <dataset root> --repo-id xsteer/e2e-robotwin [--limit N]

Runs in a Python with lerobot 0.4.x (it imports neither the harness nor a simulator). One
dataset per platform, since the action spaces and cameras differ. Follows LEAF's
scripts/lerobot_export.py. Only episodes whose replay matched the log exactly are exported
(replay.json status "match").

Features (one frame per row of frames.npz; frame t = observation before action t, action t):
  observation.images.<camera>   RGB video per camera (RoboTwin / RoboDojo: head, left_wrist,
                                right_wrist)
  observation.state             per arm: joints (6) + measured gripper opening (1), left then
                                right (RoboTwin: the layout of its own qpos policies)
  observation.ee_pose           per arm: end link xyz + wxyz (platform ee frame), left then right
  action                        the platform's native action the harness sent (RoboTwin: 14
                                qpos targets; RoboDojo: 16 ee targets)
  annotation.command_index      index of the robot command in the episode's command log
  annotation.phase              0 command motion, 1 hold after finish (not a model action)
  annotation.episode_success    1 / 0
Sidecars under xsteer/: annotations/episode_<index>.json (the full annotation.json),
episodes.jsonl (flat per-episode table: system, entry, split, success, cost, ...).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

ARMS = ("left", "right")


def frames_of(path: Path):
    """Decode an mp4 into RGB frames with ffmpeg (no PyAV dependency on the exact codec)."""
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=width,height", "-of", "csv=p=0", str(path)],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    w, h = (int(x) for x in probe.stdout.strip().split(","))
    proc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )  # fmt: skip
    size = w * h * 3
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3)
    finally:
        proc.kill()
        proc.wait()


def episodes(raw: Path, limit: int | None) -> list[Path]:
    found = []
    for replay in sorted(raw.rglob("replay.json")):
        report = json.loads(replay.read_text())
        if report.get("status") == "match" and (replay.parent / "frames.npz").exists():
            found.append(replay.parent)
    return found[:limit] if limit else found


def features(sample: Path, ann: dict) -> dict:
    fr = np.load(sample / "frames.npz")
    f32 = lambda n, names: {"dtype": "float32", "shape": (n,), "names": names}  # noqa: E731
    i64 = {"dtype": "int64", "shape": (1,), "names": None}
    feats = {}
    for camera in ann["cameras"]:
        first = next(frames_of(sample / f"{camera}.mp4"))
        feats[f"observation.images.{camera}"] = {
            "dtype": "video", "shape": first.shape, "names": ["height", "width", "channels"],
        }  # fmt: skip
    names = [f"{arm}_{n}" for arm in ARMS for n in [f"joint{i}" for i in range(1, 7)] + ["gripper"]]
    feats["observation.state"] = f32(len(names), names)
    pose = [f"{arm}_{k}" for arm in ARMS for k in ("x", "y", "z", "qw", "qx", "qy", "qz")]
    feats["observation.ee_pose"] = f32(len(pose), pose)
    feats["action"] = f32(int(fr["action"].shape[1]), None)
    feats["annotation.command_index"] = i64
    feats["annotation.phase"] = i64
    feats["annotation.episode_success"] = i64
    return feats


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--raw", type=Path, required=True, help="<raw root>/<platform>")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    eps = episodes(args.raw, args.limit)
    if not eps:
        raise SystemExit(f"no matching recorded episodes under {args.raw}")
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; refusing to overwrite")
    first_ann = json.loads((eps[0] / "annotation.json").read_text())
    ds = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=int(round(first_ann["fps"])),
        features=features(eps[0], first_ann),
        root=args.out,
        robot_type=f"{first_ann['platform']}-aloha-arx5",
        use_videos=True,
    )
    side = args.out / "xsteer"
    (side / "annotations").mkdir(parents=True, exist_ok=True)
    table = []
    for index, d in enumerate(eps):
        ann = json.loads((d / "annotation.json").read_text())
        fr = np.load(d / "frames.npz")
        n = len(fr["action"])
        state = np.concatenate(
            [np.concatenate([fr[f"{arm}.joint_pos"], fr[f"{arm}.gripper"]], 1) for arm in ARMS], 1
        ).astype(np.float32)
        pose = np.concatenate([fr[f"{arm}.ee_pose"] for arm in ARMS], 1).astype(np.float32)
        videos = {c: frames_of(d / f"{c}.mp4") for c in ann["cameras"]}
        success = int(bool(ann["success"]))
        for k in range(n):
            frame = {f"observation.images.{c}": next(v) for c, v in videos.items()}  # noqa: B023
            frame.update({
                "observation.state": state[k],
                "observation.ee_pose": pose[k],
                "action": fr["action"][k].astype(np.float32),
                "annotation.command_index": np.array([fr["command"][k]], np.int64),
                "annotation.phase": np.array([fr["phase"][k]], np.int64),
                "annotation.episode_success": np.array([success], np.int64),
                "task": ann["instruction"],
            })  # fmt: skip
            ds.add_frame(frame)
        for video in videos.values():
            video.close()
        ds.save_episode()
        shutil.copy2(d / "annotation.json", side / "annotations" / f"episode_{index:06d}.json")
        table.append({
            "episode_index": index, "frames": n, "platform": ann["platform"], "batch": ann["batch"],
            "system": ann["system"], "entry_id": ann["entry_id"], "seed": ann["seed"],
            "split": ann["split"], "task": ann["task"], "success": ann["success"],
            "progress": ann["progress"], "cost": ann["cost"], "orientation": ann["orientation"],
            "git_commit": ann["git_commit"],
        })  # fmt: skip
        print(f"episode {index}: {ann['entry_id']} {ann['system']} {n} frames", flush=True)
    ds.finalize()
    shutil.rmtree(args.out / "images", ignore_errors=True)  # lerobot's temporary frames
    (side / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in table))
    print(f"{len(eps)} episodes -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
