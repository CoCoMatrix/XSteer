"""One immutable result per planned episode. Missing or unstable scenes are unscored."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import tempfile
from .plan import check, check_text


def store(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(raw)
    try:
        try:
            os.link(tmp, path)
        except FileExistsError:
            check(path.read_bytes() == raw, "Existing file conflicts with this run")
    finally:
        tmp.unlink()


def result_path(root, row, group="episodes"):
    return root / group / row["entry_id"] / (str(row["seed"]) + ".json")


def validate(record, row, run):
    for field in ("entry_id", "task", "seed", "split", "video_sha256"):
        check(record.get(field) == row.get(field), "Episode mismatch: " + field)
    check(record["run"] == run, "Mixed run identities")
    check(type(record["success"]) is bool and record["steps"] > 0 and record["calls"] > 0,
          "Unscorable result")
    audit = record["input"]
    check_text(audit["instruction"], row["instruction"])
    for key in ("attn_window", "frame_chunk_size", "action_per_frame", "cameras"):
        check(audit[key] == run[key], "Wrong model input: " + key)
    check(audit["video_sha256"] == row["video_sha256"] and audit["text_sha256"]
          and audit["latent_sha256"], "Incomplete conditioning audit")


def summarize(root, plan, plan_sha):
    run = json.loads((root / "run.json").read_bytes())
    check(run["plan_sha256"] == plan_sha, "Wrong plan for output directory")
    groups = defaultdict(Counter)
    for row in plan["episodes"]:
        path = result_path(root, row)
        if path.exists():
            record = json.loads(path.read_bytes())
            validate(record, row, run)
            state = "success" if record["success"] else "failure"
        else:
            state = "unstable" if result_path(root, row, "unstable").exists() else "pending"
        mapped = ["standard_" + split for split in plan.get("parents", {}).get(row["task"], {})]
        for key in ("overall", row["split"], row["entry_id"], *mapped):
            groups[key][state] += 1
    output = {}
    for key, counts in groups.items():
        n = counts["success"] + counts["failure"]
        output[key] = dict(planned=sum(counts.values()), scored=n, success=counts["success"],
                           sr=counts["success"] / n if n else None,
                           unstable=counts["unstable"], pending=counts["pending"])
    return output
