"""Mount a maintainer's existing formal archive into the private evaluator input layout."""

import argparse
import json
from pathlib import Path


def link(target, destination):
    target = target.resolve(strict=True)
    if not target.is_dir():
        raise ValueError(f"Expected directory: {target}")
    if destination.exists() and destination.resolve() == target:
        return
    destination.symlink_to(target, target_is_directory=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-manifest", type=Path, required=True, help="Original formal campaign manifest"
    )
    parser.add_argument(
        "--platform-snapshots",
        type=Path,
        required=True,
        help="Earlier frozen platforms and native origin proofs",
    )
    parser.add_argument(
        "--spout-snapshot", type=Path, required=True, help="Corrected Spout platform snapshot"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archived = json.loads(args.archive_manifest.read_text())["instances"]
    manifest = Path(__file__).resolve().parents[1] / "xsteer" / "tracks" / "iterate_roster.json"
    frozen = json.loads(manifest.read_text())["instances"]
    if {r["key"] for r in archived} != {r["key"] for r in frozen}:
        raise ValueError("Wrong formal roster")
    for r in archived:
        path = Path(r["case"])
        case = json.loads(path.read_text())
        folder = args.output / r["key"]
        folder.mkdir(exist_ok=True)
        if (case["task"], case["seed"], case["episode1_final_success"]) != (
            r["task"],
            int(r["seed"]),
            r["a_success"],
        ):
            raise ValueError(f"Incorrect source binding: {r['key']}")
        local_case = dict(case, source="A")
        if "camera_snapshot" in local_case:
            local_case["camera_snapshot"] = "cameras"
        case_file = folder / "case.json"
        if case_file.exists() and json.loads(case_file.read_text()) != local_case:
            raise ValueError(f"Different case already staged for {r['key']}")
        case_file.write_text(json.dumps(local_case))
        link(path.parent / case["source"], folder / "A")
        if case.get("camera_snapshot"):
            link(path.parent / case["camera_snapshot"], folder / "cameras")
    assets = args.output / "assets"
    assets.mkdir(exist_ok=True)
    profiles = {
        "kitchen": "robocasa_paper_20261202",
        "placement": "robocasa_paper_ep_extension_20261203",
        "native": "robocasa_paper_n_20261203",
        "storage": "storage",
    }
    roots = {name: args.platform_snapshots / folder for name, folder in profiles.items()}
    roots["spout"] = args.spout_snapshot
    for name, p in roots.items():
        link(p / "platforms/robocasa365/examples", assets / name)
    link(args.platform_snapshots / "origin_proofs", assets / "origin_proofs")


if __name__ == "__main__":
    main()
