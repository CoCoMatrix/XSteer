"""CPU preflight for one Motion task's pinned inputs and validation records.

This does not run Isaac or replace check_task_isaac.py. Optional asset/evidence
checks only read existing files; they never download or rewrite shared assets.
Physical diagnostics remain in run_motion_candidate.py / solve_deposit_coin.py.
"""

import argparse
import hashlib
import json
from pathlib import Path

from platforms.robodojo.tasks import SOLVERS, TASKS
from platforms.robodojo.tasks._motion_layout import LAYOUTS
from platforms.robodojo.tools.fetch_deposit_coin_assets import valid
from platforms.robodojo.variants.instruct.motion import TASK_BUILDERS

PLATFORM_ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_task(task, *, platform_root=PLATFORM_ROOT, robodojo_root=None, verify_evidence=False):
    """Check one task only; return CPU provenance, not a new physics result."""
    entries = TASK_BUILDERS[task]()
    env = platform_root / "env"
    docs = platform_root / "tasks" / "docs" / task
    source = json.loads((env / "layouts" / f"{task}.sources.json").read_text())
    lock = json.loads((env / "sources.lock.json").read_text())
    require(source["revision"] == lock["assets"]["revision"], "Asset revision drift")
    require(source["robodojo_commit"] == lock["robodojo"]["commit"], "Native source drift")
    require(source["base_task"] == TASKS[task] and task in SOLVERS, "Task registration drift")
    require(source["task"] == task, "Wrong task source record")
    require(len(source["layouts"]) == 1, "Only one validated pilot layout is declared")
    pin = source["layouts"][0]
    require(pin["pilot_seed"] == 0 and pin["layout_set"] == 0, "Pilot seed mapping drift")
    layout_path = env / "layouts" / pin["local_path"]
    data = layout_path.read_bytes()
    require(
        hashlib.sha256(data).hexdigest() == pin["sha256"] == pin["layout_sha256"],
        "Pinned layout bytes changed",
    )
    # Evaluation seeds: seed -> pinned file (sha256-pinned); seed 0 is the pilot layout.
    seed_files = source.get("seeds", {})
    require(
        seed_files.get("0", {}).get("sha256") == pin["sha256"], "Seed 0 is not the pilot layout"
    )
    for seed, record in seed_files.items():
        path = env / "layouts" / record["local_path"]
        require(
            path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"],
            f"Pinned layout for seed {seed} changed",
        )
    layout = json.loads(data)
    labels = {
        record["label"]
        for kind in ("Rigid", "Geometry")
        for records in layout.get(kind, {}).values()
        for record in records
    }
    files = {}
    for name in source["asset_manifests"]:
        manifest = json.loads((env / name).read_text())
        require(manifest["revision"] == source["revision"], "Manifest revision drift")
        for item in manifest["files"]:
            require(
                item.get("sha256") or item.get("lfs", {}).get("sha256") or item.get("blobId"),
                f"Missing asset checksum: {item['rfilename']}",
            )
            files[item["rfilename"]] = item
    require(pin["upstream_path"] in files, "Upstream layout missing from asset manifests")
    require(valid(layout_path, files[pin["upstream_path"]]), "Layout/manifest checksum mismatch")
    packaged_inputs = {}
    if robodojo_root is not None:
        # Revised obstacle tasks load their byte-pinned package layout directly.
        # Do not require copying that layout into the original asset directory.
        package_layout_used = source["base_task"] in LAYOUTS and all(
            e.task_kwargs.get("official_layout_index") == pin.get("official_layout_index")
            and pin.get("official_layout_index") is not None
            for e in entries
        )
        missing = []
        for name, item in files.items():
            installed = robodojo_root / name
            if package_layout_used and name == pin["upstream_path"] and not installed.exists():
                packaged_inputs[name] = str(layout_path)
                installed = layout_path
            if not valid(installed, item):
                missing.append(name)
        require(not missing, f"Missing or invalid assets: {missing}")

    validation = json.loads((docs / "VALIDATION.json").read_text())
    for name, expected in validation["runtime_source_sha256"].items():
        path = platform_root.parents[1] / name
        require(
            hashlib.sha256(path.read_bytes()).hexdigest() == expected,
            f"Validated runtime source changed; refresh physical evidence: {name}",
        )
    recorded = {e["entry"]["entry_id"]: e for e in validation["entries"]}
    require(set(recorded) == {e.entry_id for e in entries}, "Validation entry coverage drift")
    for entry in entries:
        record = recorded[entry.entry_id]
        eval_seeds = record.get("eval_seeds", {}).get("seeds")
        require(entry.task == task and entry.seeds[:1] == [0], "Task or seed drift")
        require(entry.seeds == eval_seeds, "Evaluation seeds differ from the validated record")
        require(
            all(str(s) in seed_files for s in entry.seeds),
            "Evaluation seed without a pinned layout",
        )
        require(entry.task_kwargs["layout_set"] == 0, "Layout set drift")
        targets = {target for step in entry.reference_plan for target in step.target_ids}
        require(targets <= labels, f"Unknown reference targets: {targets - labels}")
        require(
            # acceptance is main's review state, not part of the validated physical entry
            {k: v for k, v in record["entry"].items() if k != "acceptance"}
            == entry.model_dump(mode="json", exclude_none=True, exclude={"acceptance"}),
            "Validated SuiteEntry changed",
        )
        summary = record["shared_check"]["summary"]
        require(summary["passed"], "Recorded shared checker did not pass")
        row = next(e for e in summary["entries"] if e["entry_id"] == entry.entry_id)
        # The reference solver is physically validated on pilot seed 0; the other evaluation
        # seeds are scene-validated (record["eval_seeds"]), not solver-validated.
        require(
            row["solved_seeds"] == [0] == row["seeds"] and not row["failures"], "Unsolved entry"
        )
        if verify_evidence:
            for artifact in (
                record["shared_check"],
                record["physical_result"],
                *record["eval_seeds"]["evidence"],
            ):
                path = Path(artifact["path"])
                require(
                    hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"],
                    f"Archived evidence changed: {path}",
                )
    for name in ("README.md", "VALIDATION.md"):
        require((docs / name).is_file(), f"Missing task document: {name}")
    return {
        "task": task,
        "passed": True,
        "scope": "CPU contract and provenance only; no simulator execution",
        "entry_ids": list(recorded),
        "layout_sha256": pin["sha256"],
        "asset_files": len(files),
        "installed_assets_verified": robodojo_root is not None,
        "packaged_layout_inputs": packaged_inputs,
        "archived_evidence_verified": verify_evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASK_BUILDERS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report file")
    parser.add_argument("--robodojo-root", type=Path, help="Read-only installed asset verification")
    parser.add_argument("--verify-evidence", action="store_true", help="Requires the archive mount")
    args = parser.parse_args()
    report = audit_task(
        args.task, robodojo_root=args.robodojo_root, verify_evidence=args.verify_evidence
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
