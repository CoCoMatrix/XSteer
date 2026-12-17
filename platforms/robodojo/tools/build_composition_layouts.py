"""Build the pinned Composition layouts: pour_liquid_into_cup + objects of a second mother.

Every added object is copied verbatim (pose included) from an official eval layout of
the mother task it comes from; nothing in the pour scene moves. Run with the asset
root that holds Eval_Layout/RoboDojo/arx_x5/0, e.g.

    python -m platforms.robodojo.tools.build_composition_layouts --assets $ROBODOJO/Assets
"""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

REVISION = "1127bda94f172d757386945af3eb3a6754d1a4e6"
SET = "Eval_Layout/RoboDojo/arx_x5/0"
POUR_FILES = (0, 1)  # pilot seed i <- pour_liquid_into_cup_i.json
OUT = Path(__file__).resolve().parents[1] / "env/layouts"
# Nut/bolt must stay this far (xy, m) from the bottle and the cup so the pour is unchanged.
CLEARANCE = 0.16


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(root, name):
    path = root / SET / f"{name}.json"
    return path, json.loads(path.read_text())


def xy(record):
    return record["default_pos"][:2]


def far(record, others):
    return all(
        ((xy(record)[0] - o[0]) ** 2 + (xy(record)[1] - o[1]) ** 2) ** 0.5 > CLEARANCE
        for o in others
    )


def add(layout, kind, record):
    layout[kind].setdefault(record["category"], []).append(deepcopy(record))


def dustbin(root, pour, _):
    path, src = load(root, "put_bottles_into_dustbin_0")
    rec = src["Geometry"]["dustbin"][0]
    add(pour, "Geometry", rec)
    # The dustbin stands on the floor beside put_bottles' narrower table; under the
    # pour scene's 1.4 m table it would sit below the table top. Use that table too.
    pour["Table"] = deepcopy(src["Table"])
    return [
        {
            "from": str(path.relative_to(root)),
            "source_sha256": sha(path),
            "copied": ["dustbin", "Table"],
        }
    ]


def drawer(root, pour, _):
    path, src = load(root, "organize_table_0")
    rec = src["Geometry"]["drawer"][0]
    add(pour, "Geometry", rec)
    return [{"from": str(path.relative_to(root)), "source_sha256": sha(path), "copied": ["drawer"]}]


def screw(root, pour, _):
    occupied = [xy(r) for cat in pour["Rigid"].values() for r in cat]
    for i in range(54):
        path, src = load(root, f"fasten_screws_{i}")
        nuts = {r["label"]: r for r in src["Rigid"]["factory_nut"]}
        bolts = {r["label"]: r for r in src["Geometry"]["factory_bolt"]}
        for k in range(3):
            nut, bolt = nuts[f"nut{k}"], bolts[f"bolt{k}"]
            if far(nut, occupied) and far(bolt, occupied) and far(nut, [xy(bolt)]):
                nut, bolt = deepcopy(nut), deepcopy(bolt)
                nut["label"], bolt["label"] = "nut", "bolt"
                add(pour, "Rigid", nut)
                add(pour, "Geometry", bolt)
                return [
                    {
                        "from": str(path.relative_to(root)),
                        "source_sha256": sha(path),
                        "copied": [f"nut{k} -> nut", f"bolt{k} -> bolt"],
                        "color_index": nut["category_idx"],
                    }
                ]
    raise RuntimeError("no official nut/bolt pair clears the pour scene")


TASKS = {
    "pour_liquid_then_dustbin_composition": (
        dustbin,
        "dustbin and table from put_bottles_into_dustbin",
    ),
    "pour_liquid_then_drawer_composition": (drawer, "drawer from organize_table"),
    "pour_liquid_then_fasten_screw_composition": (
        screw,
        "one same-color nut/bolt pair from fasten_screws",
    ),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets", type=Path, required=True)
    ap.add_argument("--pour", type=int, nargs="+", default=list(POUR_FILES))
    ap.add_argument("--skip", nargs="*", default=[], help="task:index pairs to leave out")
    args = ap.parse_args()
    root = args.assets
    skip = {tuple(s.split(":")) for s in args.skip}
    for task, (fn, what) in TASKS.items():
        records = []
        for seed in args.pour:
            if (OUT / task / f"{seed}.json").exists() or (task, str(seed)) in skip:
                continue  # existing pinned files are never rewritten
            path, pour = load(root, f"pour_liquid_into_cup_{seed}")
            added = fn(root, pour, seed)
            out = OUT / task / f"{seed}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(pour, indent=2) + "\n")
            records.append(
                {
                    "pilot_seed": seed,
                    "base": str(path.relative_to(root)),
                    "base_sha256": sha(path),
                    "added": added,
                    "layout_sha256": sha(out),
                }
            )
        if args.pour != list(POUR_FILES):
            path = OUT / f"{task}.seeds50.json"
            old = json.loads(path.read_text())["layouts"] if path.exists() else []
            path.write_text(
                json.dumps(
                    {
                        "revision": REVISION,
                        "scope": "Extra layouts for the seeds50 entry: official "
                        f"pour_liquid_into_cup eval set 0 file <seed> plus the {what}, "
                        "built as the pilot files.",
                        "layouts": old + records,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(task, len(records), "new")
            continue
        sources = {
            "revision": REVISION,
            "scope": f"Pilot layouts for {task}: official pour_liquid_into_cup eval set 0 files "
            f"0 and 1, plus the {what}, copied with its official pose. Pour objects unchanged. "
            "Not held-out.",
            "layouts": records,
        }
        (OUT / f"{task}.sources.json").write_text(json.dumps(sources, indent=2) + "\n")
        print(task, [r["added"] for r in records])


if __name__ == "__main__":
    main()
