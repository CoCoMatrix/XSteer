"""Add pinned eval layouts for the 50-seed RoboDojo Rebind-A / Semantic-A entries.

Existing pinned files (0.json, 1.json) are never rewritten. New files come from the official
eval set 0 (HF revision below). A new file is named by its official index, or 100 + index when
that number is already taken by an existing pilot file built from another source. Official files
already pinned, and the layouts used by the Imitate demos, are skipped. Scene edits are the ones
the existing pilot files carry; every other file is copied verbatim. Each dir's
``<task>.seeds50.json`` records source, sha256 and the edit per new file.

    python -m platforms.robodojo.tools.build_seeds50_layouts --official <.../arx_x5/0>
"""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

REVISION = "1127bda94f172d757386945af3eb3a6754d1a4e6"
OUT = Path(__file__).resolve().parents[1] / "env/layouts"
DEMO = {"organize_table": {10}, "fasten_screws": {36}}  # Imitate demo layouts (official index)
# Official files a pilot file was edited from (organize_table 1 -> pilot 1, alarm shifted).
PILOT_SRC = {"organize_table": {1}}
SCREW_COLORS = {1, 2, 3}  # red, blue, white: the colors fasten_screws_rebind pairings use


def sha(b):
    return hashlib.sha256(b).hexdigest()


def pumpkin(layout):
    mug = next(r for r in layout["Rigid"]["mug"] if r["label"] == "mug0")
    old = mug["category_idx"]
    mug["category_idx"] = 14
    mug["physics"]["mass"], mug["physics"]["friction"] = 0.22, 0.38
    return {"label": "mug0", "old_asset": old, "new_asset": 14, "mass": 0.22, "friction": 0.38}


def silver_coin(layout):
    stand = deepcopy(layout["Geometry"]["vertical_coin_stand"][0])
    coin = deepcopy(next(r for r in layout["Rigid"]["coin"] if r["label"] == "coin0"))
    stand["label"] = "silver_coin_stand"
    coin["label"] = "coin1"
    coin["relative_plane"] = coin["relative_plane"].replace(
        "vertical_coin_stand/", "silver_coin_stand/", 1
    )
    for r in (stand, coin):
        r["default_pos"][0] += 0.10
    layout["Geometry"]["vertical_coin_stand"].append(stand)
    layout["Rigid"]["coin"].append(coin)
    return {"added_coin": "coin1", "added_stand": "silver_coin_stand", "offset_x_m": 0.1}


def screw_colors(layout):
    """Recolor the three same-color nut/bolt pairs to red, blue, white (one mesh for all colors)."""
    nuts = {r["label"]: r for r in layout["Rigid"]["factory_nut"]}
    bolts = {r["label"]: r for r in layout["Geometry"]["factory_bolt"]}
    before = [nuts[f"nut{k}"]["category_idx"] for k in range(3)]
    if {nuts[f"nut{k}"]["category_idx"] for k in range(3)} == SCREW_COLORS:
        return None  # already red/blue/white: verbatim
    assert all(
        nuts[f"nut{k}"]["category_idx"] == bolts[f"bolt{k}"]["category_idx"] for k in range(3)
    )
    keep = [c if c in SCREW_COLORS else None for c in before]
    free = [c for c in sorted(SCREW_COLORS) if c not in keep]
    after = [c if c is not None and keep.index(c) == k else free.pop(0) for k, c in enumerate(keep)]
    for k, c in enumerate(after):
        nuts[f"nut{k}"]["category_idx"] = bolts[f"bolt{k}"]["category_idx"] = c
    return {"nut_bolt_category_idx_before": before, "after": after}


CLASSIFY_SET = {"pen", "action_camera", "toy_car"}  # classify_objects_semantic needs exactly these


def classify_ok(layout):
    return set(layout["Rigid"]) == CLASSIFY_SET


def mug_roles_ok(layout):
    """After the pumpkin swap of mug0, the other two mugs must be brown (7) and other (4 or 5)."""
    rest = sorted(r["category_idx"] for r in layout["Rigid"]["mug"] if r["label"] != "mug0")
    return len(rest) == 2 and 7 in rest and any(x in (4, 5) for x in rest) and len(set(rest)) == 2


# pinned dir -> (official mother, edit or None, filter or None)
PLAN = {
    "classify_objects_semantic": ("classify_objects", None, classify_ok),
    "fill_pen_holder_semantic": ("fill_pen_holder", None, None),
    "organize_table_semantic": ("organize_table", None, None),
    "fasten_screws_rebind": ("fasten_screws", screw_colors, None),
    "hang_mugs_semantic": ("hang_mugs", pumpkin, mug_roles_ok),
    "deposit_coin_semantic": ("deposit_coin", silver_coin, None),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--official", type=Path, required=True)
    ap.add_argument("--jitter-classify", action="store_true")
    ap.add_argument("--jitter-hang", action="store_true")
    ap.add_argument("--jitter-classify-extra", action="store_true")
    args = ap.parse_args()
    root = args.official
    if args.jitter_classify_extra:  # 4th jitter per fitting file, appended as seeds 224-231
        d = OUT / "classify_objects_semantic"
        return jitter(
            "classify_objects_semantic",
            sorted(int(p.stem) for p in d.glob("*.json") if int(p.stem) < 200),
            1,
            224,
            j_start=3,
            keep_old=True,
        )
    if args.jitter_hang:
        d = OUT / "hang_mugs_semantic"
        return jitter(
            "hang_mugs_semantic",
            sorted(int(p.stem) for p in d.glob("*.json") if int(p.stem) < 200),
            6,
            200,
        )
    if args.jitter_classify:
        d = OUT / "classify_objects_semantic"
        return jitter(
            "classify_objects_semantic",
            sorted(int(p.stem) for p in d.glob("*.json") if int(p.stem) < 200),
            3,
            200,
        )
    for task, (mother, edit, keep) in PLAN.items():
        d = OUT / task
        existing = {p.read_bytes() for p in d.glob("*.json")}
        taken = {int(p.stem) for p in d.glob("*.json")}
        # Official indices the pilot files already copy (verbatim or edited source).
        used = set()
        for p in sorted(root.glob(f"{mother}_*.json")):
            stem = p.stem[len(mother) + 1 :]
            if not stem.isdigit():
                continue
            i = int(stem)
            src = p.read_bytes()
            pilot = {0, 1} & taken
            if src in existing or (edit and _edited_same(src, edit, d, pilot)):
                used.add(i)
        records = []
        for p in sorted(
            root.glob(f"{mother}_*.json"),
            key=lambda p: (
                int(p.stem.rsplit("_", 1)[1]) if p.stem.rsplit("_", 1)[1].isdigit() else -1
            ),
        ):
            stem = p.stem[len(mother) + 1 :]
            if not stem.isdigit():
                continue
            i = int(stem)
            if i in used or i in DEMO.get(mother, ()) or i in PILOT_SRC.get(mother, ()):
                continue
            src = p.read_bytes()
            layout = json.loads(src)
            if keep and not keep(layout):
                continue
            change = edit(layout) if edit else None
            name = i if i not in taken else 100 + i
            assert name not in taken, (task, name)
            out = d / f"{name}.json"
            body = (json.dumps(layout, indent=2) + "\n").encode() if change else src
            out.write_bytes(body)
            taken.add(name)
            records.append(
                {
                    "seed": name,
                    "official_index": i,
                    "source": f"Assets/Eval_Layout/RoboDojo/arx_x5/0/{p.name}",
                    "source_sha256": sha(src),
                    "layout_sha256": sha(body),
                    "edit": change,
                }
            )
        note = {
            "revision": REVISION,
            "skipped_official": sorted(
                used | DEMO.get(mother, set()) | PILOT_SRC.get(mother, set())
            ),
            "recipe": (edit.__name__ if edit else "verbatim copy")
            + ("; filter " + keep.__name__ if keep else ""),
            "layouts": records,
        }
        (OUT / f"{task}.seeds50.json").write_text(json.dumps(note, indent=2) + "\n")
        print(task, len(records), "new; skipped", note["skipped_official"])


def jitter(task, sources, per_source, first_name, j_start=0, keep_old=False):
    """Seeded planar jitter of every Rigid object of each source file in env/layouts/<task>.

    Each object moves 3-6 cm in a random direction inside its native xlim/ylim; the objects keep
    their left-to-right order and side of the table centre, and no pair gets closer than 0.9x the
    source's closest pair. Rotation, height and everything else are unchanged. Output files are
    named first_name, first_name + 1, ...; source, sha256 and offsets go to <task>.seeds50.json.
    """
    import math
    import random

    d = OUT / task
    note_path = OUT / f"{task}.seeds50.json"
    note = json.loads(note_path.read_text())
    if not keep_old:
        note["layouts"] = [r for r in note["layouts"] if r.get("recipe") != "jitter"]
    name = first_name
    for n in sources:
        src = (d / f"{n}.json").read_bytes()
        for j in range(j_start, j_start + per_source):
            rng = random.Random(f"{task}-jitter-{n}-{j}")
            for _ in range(20000):
                layout = json.loads(src)
                objs = sorted(
                    (r for rs in layout["Rigid"].values() for r in rs),
                    key=lambda r: r["default_pos"][0],
                )
                before = [list(r["default_pos"][:2]) for r in objs]
                gap = min(math.dist(a, b) for i, a in enumerate(before) for b in before[i + 1 :])
                offsets = []
                for r in objs:
                    ang, dist = rng.uniform(0, 2 * math.pi), rng.uniform(0.03, 0.06)
                    dx, dy = dist * math.cos(ang), dist * math.sin(ang)
                    r["default_pos"][0] += dx
                    r["default_pos"][1] += dy
                    offsets.append({"label": r["label"], "dx": round(dx, 5), "dy": round(dy, 5)})
                after = [r["default_pos"][:2] for r in objs]
                inside = all(
                    r["xlim"][0] <= p[0] <= r["xlim"][1] and r["ylim"][0] <= p[1] <= r["ylim"][1]
                    for r, p in zip(objs, after, strict=True)
                )
                order = all(after[i][0] < after[i + 1][0] for i in range(len(after) - 1))
                side = all((a[0] > 0) == (b[0] > 0) for a, b in zip(before, after, strict=True))
                spaced = (
                    min(math.dist(a, b) for i, a in enumerate(after) for b in after[i + 1 :])
                    >= 0.9 * gap
                )
                if inside and order and side and spaced:
                    break
            else:
                print("no valid jitter for", task, n, j)
                continue
            body = (json.dumps(layout, indent=2) + "\n").encode()
            (d / f"{name}.json").write_bytes(body)
            note["layouts"].append(
                {
                    "seed": name,
                    "recipe": "jitter",
                    "source": f"{task}/{n}.json",
                    "source_sha256": sha(src),
                    "layout_sha256": sha(body),
                    "offsets": offsets,
                }
            )
            name += 1
    note_path.write_text(json.dumps(note, indent=2) + "\n")
    print(task, "jittered", sum(r.get("recipe") == "jitter" for r in note["layouts"]))


def _edited_same(src, edit, d, pilot):
    layout = json.loads(src)
    edit(layout)
    return any(layout == json.loads((d / f"{k}.json").read_bytes()) for k in pilot)


if __name__ == "__main__":
    main()
