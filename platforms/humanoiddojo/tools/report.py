"""Print the design and acceptance tables (markdown) from scenes.py and check_task summaries.

    python platforms/humanoiddojo/tools/report.py SUMMARY.json [SUMMARY.json ...]

Later summaries override earlier ones for the same entry (re-runs after fixes).
"""

from __future__ import annotations

import collections
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from platforms.humanoiddojo.scenes import OFFICIAL, SCENES  # noqa: E402
from xsteer.suite_builder import collect_entries  # noqa: E402


def evidence(entry) -> str:
    """How check_task's solver reached the goal for this entry.

    robot-executed: the robot moves the objects (official demo actions replayed open loop
    through SONIC + physics from the seed's layout). oracle: the solver edits simulator state
    (free joints, door hinge, cart pose) into the goal and lets physics settle with the robot
    standing still -- predicate satisfiable and A/B distinguishable, robot feasibility not shown.
    """
    if entry.entry_id.startswith("humanoiddojo-std-"):
        public = entry.entry_id.rsplit("-", 1)[-1].upper()
        if public in OFFICIAL and OFFICIAL[public].goal == "replay":
            return "robot-executed (demo replay)"
    return "oracle (state edit)"


def main(paths):
    rows = {}
    for pattern in paths:
        for f in sorted(glob.glob(pattern)):
            for e in json.loads(Path(f).read_text())["entries"]:
                rows[e["entry_id"]] = e
    entries = collect_entries("humanoiddojo")
    by_split = collections.defaultdict(lambda: collections.Counter())
    per_factor = collections.defaultdict(lambda: collections.Counter())
    per_scene = collections.defaultdict(lambda: collections.Counter())
    per_emb = collections.defaultdict(lambda: collections.Counter())
    per_evidence = collections.defaultdict(lambda: collections.Counter())
    evidence_rows = []
    failed = []
    for e in entries:
        r = rows.get(e.entry_id)
        state = "unchecked" if r is None else ("accepted" if not r["failures"] else "failed")
        split = e.split.value
        by_split[split][state] += 1
        per_factor[(split, e.factor or "-")][state] += 1
        scene = e.task_kwargs["task"][0]
        per_scene[scene][state] += 1
        emb = next(t for t in e.factor_tags if t.startswith("embodiment:")).split(":")[1]
        per_emb[emb][state] += 1
        per_evidence[(split, evidence(e))][state] += 1
        evidence_rows.append(
            (
                e.entry_id,
                split,
                evidence(e),
                state,
                "-" if r is None else f"{len(r['solved_seeds'])}/{len(r['seeds'])}",
            )
        )
        if state == "failed":
            failed.append(
                (
                    e.entry_id,
                    f"{len(r['solved_seeds'])}/{len(r['seeds'])}",
                    r["failures"][0].split("] ", 1)[0].split("[")[-1],
                    r["failures"][0].split("] ", 1)[-1][:110],
                )
            )

    def table(title, counter, key_name):
        print(f"\n### {title}\n")
        print(f"| {key_name} | entries | accepted | failed | unchecked |")
        print("|---|---:|---:|---:|---:|")
        tot = collections.Counter()
        for k in sorted(counter, key=str):
            c = counter[k]
            n = sum(c.values())
            tot.update(c)
            label = " / ".join(k) if isinstance(k, tuple) else k
            print(f"| {label} | {n} | {c['accepted']} | {c['failed']} | {c['unchecked']} |")
        print(
            f"| **total** | **{sum(tot.values())}** | **{tot['accepted']}** | "
            f"**{tot['failed']}** | **{tot['unchecked']}** |"
        )

    table("By split", by_split, "split")
    table("By split / factor (axis)", per_factor, "split / factor")
    table(
        "By environment (H apartment, O office, R retail, I industry, S five-finger counter)",
        per_scene,
        "scene",
    )
    table("By embodiment (end effector)", per_emb, "embodiment")
    table("By solvability evidence", per_evidence, "split / evidence")
    groups = collections.Counter(s.split for s in SCENES.values() if s.split != "standard")
    print(f"\nCounterfactual groups: {dict(groups)}; official Main tasks: {len(OFFICIAL)}")
    print("\n### Failed entries\n")
    print("| entry | seeds solved | check | detail |")
    print("|---|---|---|---|")
    for row in sorted(failed):
        print("| " + " | ".join(row) + " |")
    if "--all" in sys.argv:
        print("\n### Every entry\n")
        print("| entry | split | solvability evidence | check_task | seeds solved |")
        print("|---|---|---|---|---|")
        for row in sorted(evidence_rows):
            print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main([a for a in sys.argv[1:] if not a.startswith("--")])
