"""Freeze task, seed and visual prompt without importing a simulator."""
import hashlib
import json
import re
from pathlib import Path


SPLITS = {"spatial": "target", "rebind": "target", "motion": "manner",
          "composition": "sequence", "standard": "standard",
          # Imitate tracks of the public release: same entries and instructions plus a demo.
          "imitate_target": "target", "imitate_manner": "manner",
          "imitate_sequence": "sequence"}
LEVELS = ("standard", "L0", "L1", "L2", "L3")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def safe_id(value):
    check(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value),
          "Unsafe entry or task identifier")
    return value


def check_text(text, expected=None):
    check(isinstance(text, str) and text.strip() and
          text.strip().lower().rstrip(".") != "follow the demonstration",
          "Missing task-specific instruction")
    check(expected is None or text == expected, "Instruction does not match the frozen task")
    return text


def relative_file(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    check(not Path(name).is_absolute() and path.is_relative_to(root) and path.is_file(),
          "Missing or out-of-tree input: " + str(name))
    return path


def select(suite, platform, level, ids=None):
    check(level in LEVELS and suite["platform"] == platform, "Wrong platform or level")
    chosen = {}
    for e in suite["entries"]:
        if not e.get("eval_seeds") or e["split"] not in SPLITS:
            continue
        split = SPLITS[e["split"]]
        if (split == "standard") != (level == "standard"):
            continue
        if level not in ("L0", "standard") and split != "target":
            continue
        key = safe_id(e["entry_id"])
        if ids is not None and key not in ids:
            continue
        check(key not in chosen and e["platform"] == platform, "Duplicate or foreign entry")
        seeds = e["eval_seeds"]
        check(all(type(s) is int and s >= 0 for s in seeds) and len(set(seeds)) == len(seeds),
              "Invalid or repeated seed")
        if split != "standard" or e.get("instruction") is not None:
            check_text(e.get("instruction"))
        chosen[key] = e
    check(chosen and (ids is None or set(ids) == set(chosen)), "Empty or unmatched selection")
    return chosen


def parents(variants, platform):
    groups = {}
    for key, entry in select(variants, platform, "L0").items():
        split = SPLITS[entry["split"]]
        if split in ("target", "manner"):
            groups.setdefault(entry["base_task"], {}).setdefault(split, []).append(key)
    return groups


def build(platform, args):
    suite = json.loads(args.suite.read_bytes())
    ids = json.loads(args.entries.read_bytes()) if args.entries else None
    if ids is not None:
        check(isinstance(ids, list) and len(set(ids)) == len(ids), "Expected unique entry IDs")
    chosen = select(suite, platform, args.level, ids)
    groups = {}
    if args.variants:
        check(args.level == "standard" and ids is None, "Use --variants for mapped Standard only")
        groups = parents(json.loads(args.variants.read_bytes()), platform)
        chosen = {k: e for k, e in chosen.items() if e["task"] in groups}
        check(set(groups) == {e["task"] for e in chosen.values()} and len(groups) == len(chosen),
              "Each mapped parent requires exactly one Standard entry")
    bindings = json.loads(args.bindings.read_bytes()) if args.bindings else None
    if bindings is not None:
        check(set(bindings) == set(chosen), "Demo mapping must cover the selected entries exactly")
    rows = []
    for key, e in chosen.items():
        standard = args.level == "standard"
        binding = bindings[key] if bindings is not None else {}
        name = binding.get("video") or (safe_id(e["task"]) if standard else key) + ".mp4"
        path = relative_file(args.demos, name)
        check(path.stat().st_size > 0, "Empty demonstration")
        digest = sha(path)
        check(binding.get("sha256", digest) == digest, "Demo digest mismatch")
        if standard and platform == "robotwin" and args.source == "human":
            meta = json.loads(path.with_suffix(".json").read_bytes())
            check(meta["episode"] == "robotwin/" + e["task"] and meta["video_sha256"] == digest
                  and key == "robotwin-standard-" + e["task"], "Wrong Standard human video")
        text = e.get("instruction")
        if "instruction" in binding:
            text = check_text(binding["instruction"], text)
        for seed in e["eval_seeds"]:
            row = dict(entry_id=key, task=e["task"], seed=seed, split=SPLITS[e["split"]],
                       instruction=text, video=name, video_sha256=digest)
            rows.append(row)
    return dict(platform=platform, level=args.level, source=args.source, suite_sha256=sha(args.suite),
                variants_sha256=sha(args.variants) if args.variants else None, parents=groups,
                entries=len(chosen), episodes=rows)


def verify_plan(plan, platform, suite_path=None):
    check(plan["platform"] == platform and plan["level"] in LEVELS and
          plan["source"] in ("human", "robot"), "Plan mismatch")
    rows = plan["episodes"]
    keys = [(safe_id(r["entry_id"]), r["seed"]) for r in rows]
    check(rows and len(keys) == len(set(keys)) and all(type(s) is int for _, s in keys),
          "Invalid episode identities")
    ids = {k for k, _ in keys}
    check(len(ids) == plan["entries"], "Entry count mismatch")
    if suite_path is not None:
        check(sha(suite_path) == plan["suite_sha256"], "Suite changed")
        entries = select(json.loads(suite_path.read_bytes()), platform, plan["level"], ids)
        check(set(keys) == {(k, s) for k, e in entries.items() for s in e["eval_seeds"]},
              "Plan does not cover the registered seeds")
        for r in rows:
            e = entries[r["entry_id"]]
            check((e["task"], SPLITS[e["split"]]) == (r["task"], r["split"]), "Wrong task")
            if e.get("instruction") is not None:
                check_text(r["instruction"], e["instruction"])
        return entries
