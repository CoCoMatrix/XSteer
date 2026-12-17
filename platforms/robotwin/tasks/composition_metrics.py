"""Compute policy chain success, pair-solved, and matched single-segment product.

Input rows must identify the policy, fixture, seed, condition, mode, and success.
Only policy episodes belong here: scripted oracle results do not establish policy
Standard success. Single-stage rows retain the complete fixture and its objects.
"""

import argparse
import json
from collections import defaultdict
from math import prod
from pathlib import Path


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["policy"] == "oracle":
            raise ValueError("Oracle success is not a policy Standard baseline")
        groups[(row["policy"], row["fixture"])].append(row)
    results = []
    for (policy, fixture), observations in groups.items():
        chain = {}
        singles = {i: {} for i in range(3)}
        for row in observations:
            if row["mode"] == "chain":
                key = (row["seed"], row["condition"])
                if key in chain:
                    raise ValueError("Duplicate chain seed/condition")
                chain[key] = bool(row["success"])
            elif row["mode"] == "single-stage":
                values = singles[row["stage"]]
                if row["seed"] in values:
                    raise ValueError("Duplicate single-stage seed")
                values[row["seed"]] = bool(row["success"])
            else:
                raise ValueError("Unknown mode")
        seeds = {seed for seed, _ in chain}
        if not seeds or any(set(values) != seeds for values in singles.values()):
            raise ValueError("All three single-stage controls must cover exactly the chain seeds")
        if set(chain) != {(seed, c) for seed in seeds for c in ("A", "B")}:
            raise ValueError("Both A and B are required for every seed")
        probabilities = [sum(v.values()) / len(v) for v in singles.values()]
        results.append(
            dict(
                policy=policy,
                fixture=fixture,
                seeds=len(seeds),
                chain_success_rate=sum(chain.values()) / len(chain),
                pair_solved_rate=sum(chain[(s, "A")] and chain[(s, "B")] for s in seeds)
                / len(seeds),
                standard_stage_success_rates=probabilities,
                product_null=prod(probabilities),
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(summarize(json.loads(args.input.read_text())), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
