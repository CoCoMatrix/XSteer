"""Build an offline, password-free Motion review page from selected actual rollouts."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from .motion_catalog import MOTION

PLATFORM = Path(__file__).resolve().parents[1]
SELECTION = PLATFORM / "tasks/manifests/motion_review.json"
TITLES = (
    "Fan around the baffle",
    "Card through the near / far lane",
    "Into the drawer around the baffle",
    "Press the stapler with the free arm while holding the tray",
    "Operate the switch with the named arm",
    "Carry the stamp with the far arm",
    "Grasp the phone top and insert it into the stand",
    "Grasp the shoe heel and insert it under the low guard",
    "Hold the hammer handle end and strike the target inside the rail",
)


def build_review(runs_root, output, selection):
    """Copy actual media, preserving the report and each file's content hash."""
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    output.mkdir(parents=True, exist_ok=False)
    tasks = []
    inventory = []
    overview = Image.new("RGB", (1000, 9 * 285 + 70), "#101a28")
    draw = ImageDraw.Draw(overview)
    draw.text((20, 20), "RoboTwin Motion: development candidates / actual rollouts", fill="white")
    for row, (task_id, mother, primitive, _, _) in enumerate(MOTION):
        records = []
        for name in selection[task_id]:
            source = runs_root / name
            report = json.loads((source / "result.json").read_text())
            if report["entry_id"].removesuffix("-mirror") != task_id:
                raise ValueError(f"{name} does not belong to {task_id}")
            dest = output / "runs" / name
            dest.mkdir(parents=True)
            files = [
                "result.json",
                "initial.png",
                "final.png",
                "oracle.mp4",
                "frames.json",
                "trace.npz",
            ]
            if report.get("source_archive"):
                archive = report["source_archive"]
                if archive["file"] != "sources.zip":
                    raise ValueError(f"Unexpected source archive name in {name}")
                if (
                    hashlib.sha256((source / "sources.zip").read_bytes()).hexdigest()
                    != archive["sha256"]
                ):
                    raise ValueError(f"Source archive checksum mismatch in {name}")
                files.append("sources.zip")
            for filename in files:
                path = source / filename
                if not path.is_file():
                    raise FileNotFoundError(path)
                shutil.copy2(path, dest / filename)
                inventory.append(
                    dict(
                        path=f"runs/{name}/{filename}",
                        bytes=path.stat().st_size,
                        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    )
                )
            # Keep the original evidence byte-for-byte. A separate stream-copy
            # puts the MP4 index first, so public players need not fetch the tail.
            playback = dest / "playback.mp4"
            subprocess.run(
                [
                    ffmpeg,
                    "-v",
                    "error",
                    "-i",
                    str(source / "oracle.mp4"),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(playback),
                ],
                check=True,
            )
            inventory.append(
                dict(
                    path=f"runs/{name}/playback.mp4",
                    bytes=playback.stat().st_size,
                    sha256=hashlib.sha256(playback.read_bytes()).hexdigest(),
                    derived_from=f"runs/{name}/oracle.mp4",
                    transform="ffmpeg -c copy -movflags +faststart (no re-encoding)",
                )
            )
            records.append(dict(name=name, playback_file="playback.mp4", **report))
        tasks.append(
            dict(
                task_id=task_id, title=TITLES[row], mother=mother, primitive=primitive, runs=records
            )
        )
        first = records[0]
        y = row * 285 + 65
        passed = first.get("result", {}).get("success", False)
        draw.text(
            (20, y),
            f"{task_id} / {mother} / {'rollout PASS' if passed else 'rollout FAIL'}",
            fill="white",
        )
        draw.text(
            (20, y + 20),
            f"{first['name']} / seed {first['seed']} / {first['mode']} / candidate",
            fill="#aebed2",
        )
        for i, filename in enumerate(("initial.png", "final.png")):
            with Image.open(output / "runs" / first["name"] / filename) as frame:
                frame.thumbnail((320, 240))
                overview.paste(frame, (20 + i * 340, y + 40))
        rubric = first.get("result", {}).get("rubric", {})
        failed = [name for name, value in rubric.items() if not value]
        for i, name in enumerate(failed[:10]):
            draw.text((710, y + 45 + i * 18), name, fill="#ffac9f")
    overview.save(output / "review.jpg", quality=88)
    (output / "manifest.json").write_text(json.dumps(inventory, indent=2) + "\n")
    data = json.dumps(tasks, ensure_ascii=False).replace("<", "\\u003c")
    (output / "index.html").write_text(HTML.replace("__DATA__", data))
    print(
        f"Wrote {len(tasks)} candidates / {sum(len(t['runs']) for t in tasks)} rollouts to {output}"
    )


HTML = (Path(__file__).parent / "templates/motion_review.html").read_text()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    args = parser.parse_args()
    build_review(args.runs_root, args.output, json.loads(args.selection.read_text()))


if __name__ == "__main__":
    main()
