"""Audit grounded sequences against a supplied training-stage manifest.

A token is (primitive, object class); destinations and instance identities are
intentionally dropped. This is conservative for rejection: removing distinctions
can create extra matches, but cannot hide a real subsequence match. This audit
proves exclusion only for the supplied episodes, not an unspecified full D0.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from .composition_catalog import COMPOSITIONS, ORDERS

SEGMENTS = {
    "place_mouse_pad": [("pick", "mouse"), ("place", "mouse")],
    "press_stapler": [("interact", "stapler")],
    "place_phone_stand": [("pick", "phone"), ("place", "phone")],
    "place_empty_cup": [("pick", "cup"), ("place", "cup")],
    "turn_switch": [("interact", "switch")],
    "place_container_plate": [("pick", "bowl"), ("place", "bowl")],
    "handover_block": [
        ("pick", "block"),
        ("place", "block"),
        ("pick", "block"),
        ("place", "block"),
    ],
    "click_bell": [("interact", "bell")],
    "put_object_cabinet": [
        ("pick", "rubikscube"),
        ("interact", "cabinet"),
        ("place", "rubikscube"),
    ],
}


def token(stage):
    binding = stage.get("provenance", {}).get("language_binding") or {}
    label = binding.get("label")
    if not label:
        label = "*"
    label = {"red block": "block"}.get(label, label)
    return (stage["stage"], label)


def matches_episode(candidate, stages, *, wildcard=False):
    # Concurrent arms produce overlapping annotation intervals. Permit every
    # linear extension of the known end-before-start relations, rather than
    # inventing an order by sorting interval starts.
    tokens = [token(stage) for stage in stages]
    predecessors = [
        sum(1 << j for j, other in enumerate(stages) if j != i and other["end"] < stage["start"])
        for i, stage in enumerate(stages)
    ]

    @lru_cache(None)
    def visit(mask, cursor):
        if cursor == len(candidate):
            return True
        for i, (primitive, label) in enumerate(tokens):
            if mask & (1 << i) or predecessors[i] & ~mask:
                continue
            wanted_primitive, wanted_label = candidate[cursor]
            matched = primitive == wanted_primitive and (
                label == wanted_label or (wildcard and label == "*")
            )
            if visit(mask | (1 << i), cursor + int(matched)):
                return True
        return False

    return visit(0, 0)


def audit(manifest, train_split):
    train = set(train_split["train_tasks"])
    episodes = defaultdict(list)
    for stage in manifest["stages"]:
        if stage["task"] in train and stage["source_split"] == "train":
            episodes[(stage["task"], stage["episode"])].append(stage)
    sequences = episodes
    segment_evidence = {}
    for mother, sequence in SEGMENTS.items():
        segment_evidence[mother] = [
            dict(task=t, episode=e)
            for (t, e), observed in sequences.items()
            if t == mother and matches_episode(sequence, observed)
        ]
    variants = []
    for task_id, _name, mothers, _ in COMPOSITIONS:
        for condition, order in ORDERS.items():
            sequence = [token for index in order for token in SEGMENTS[mothers[index]]]
            matches = [
                dict(task=t, episode=e)
                for (t, e), observed in sequences.items()
                if matches_episode(sequence, observed, wildcard=True)
            ]
            variants.append(
                dict(
                    entry_id=task_id + ("-B" if condition == "B" else ""),
                    sequence=sequence,
                    matching_training_episodes=matches,
                )
            )
    missing = sorted(train - {t for t, _ in sequences})
    return dict(
        scope="Supplied annotated training sample only; "
        "full D0 must be provided separately before freezing.",
        training_tasks=len(train),
        covered_tasks=len(train) - len(missing),
        missing_tasks=missing,
        episodes=len(sequences),
        segment_witnesses=segment_evidence,
        variants=variants,
        passed=not missing
        and all(segment_evidence.values())
        and not any(v["matching_training_episodes"] for v in variants),
        full_d0_verified=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    train_path = Path(__file__).parent / "manifests/train_split.json"
    result = audit(json.loads(args.manifest.read_text()), json.loads(train_path.read_text()))
    result["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    result["train_split_sha256"] = hashlib.sha256(train_path.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("variants", "segment_witnesses")},
            ensure_ascii=False,
        )
    )
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
