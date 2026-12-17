"""Scene pre-check for Rebind tasks: records, functional points, joints and RGB per seed.

Runs native mother tasks (or rebind tasks) through the adapter; writes report.json and
one RGB per camera per seed. Development aid, not acceptance evidence.
"""

import argparse
import json
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from platforms.robodojo.adapter import RoboDojoAdapter
from xsteer.schema.suite import SuiteEntry

TAGS = {
    "make_toast": [("toaster", "toast_slot1", "passive"), ("toaster", "toast_slot2", "passive")],
    "play_Xylophone": [("mallet", "beat", "active")]
    + [("xylophone", f"hit_{k}", "passive") for k in range(8)],
    "store_laptop_and_headphones": [
        ("headset", "headband_bridge", "active"),
        ("stand", "support_cradle", "passive"),
        ("laptop", "bottom", "active"),
    ],
    "pack_objects_into_box": [("box", "box_bottom", "passive")]
    + [(k, "checkpoint", "active") for k in ("car", "electric_toothbrush", "hammer")],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--kwargs", default="{}")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    adapter = RoboDojoAdapter()
    report = {"task": a.task, "seeds": {}}
    entry = SuiteEntry(
        entry_id=f"inspect-{a.task}",
        platform="robodojo",
        track="instruct",
        split="rebind",
        base_task=a.task,
        task=a.task,
        task_kwargs={"layout_set": 0, **json.loads(a.kwargs)},
        seeds=a.seeds,
        instruction="inspect",
        reference_plan=[{"subtask": "inspect", "predicate": "inspect"}],
        factor="inspect",
    )
    try:
        for seed in a.seeds:
            adapter.reset(entry, seed)
            env = adapter.env
            lm = env.scene_manager.layout_manager
            rec = {}
            for kind in ("Rigid", "Geometry", "Articulation"):
                for r in lm.get_layout_records(0, kind):
                    pos, q = lm.get_instance_pose(0, label=r["label"], relative=False)
                    bbox = np.asarray(lm.get_instance_bbox_vertices(r["inst_name"], 0), dtype=float)
                    rec[r["label"]] = {
                        "kind": kind,
                        "category": r.get("category"),
                        "category_idx": r.get("category_idx"),
                        "pos": np.asarray(pos, dtype=float).round(4).tolist(),
                        "quat": np.asarray(q, dtype=float).round(4).tolist(),
                        "bbox_min": bbox.min(0).round(4).tolist(),
                        "bbox_max": bbox.max(0).round(4).tolist(),
                    }
                    if kind == "Articulation":
                        obj = lm.get_scene_object(0, r["inst_name"])
                        rec[r["label"]]["joints"] = {
                            n: {
                                k: (float(v) if np.isscalar(v) else str(v))
                                for k, v in obj.get_joint_info(n).items()
                            }
                            for n in obj.dof_names
                        }
                        meta = lm.get_instance_metadata(0, inst_name=r["inst_name"])
                        rec[r["label"]]["passive_functional"] = {
                            k: v.get("parent_joint")
                            for k, v in meta.get("passive", {}).get("functional", {}).items()
                        }
            funcs = {}
            for label, tag, typ in TAGS.get(a.task.replace("_rebind", ""), []):
                inst = next(
                    r
                    for r in [
                        *lm.get_layout_records(0, "Rigid"),
                        *lm.get_layout_records(0, "Geometry"),
                        *lm.get_layout_records(0, "Articulation"),
                    ]
                    if r["label"] == label
                )["inst_name"]
                pts = lm.get_functional_points(
                    tag=tag,
                    type=typ,
                    config=lm.get_instance_metadata(0, inst_name=inst),
                    ret="list",
                    obj_name=inst,
                    env_idx=0,
                )
                funcs[f"{label}.{tag}"] = np.asarray(pts, dtype=float).round(4).tolist()
            obs = adapter._observe()
            for cam, f in obs["vision"].items():
                Image.fromarray(f["color"]).save(a.output / f"seed{seed}_{cam}.png")
            layout = env.seed_manager.get_seed_scene_info(env.env_seeds[0])
            report["seeds"][seed] = {
                "records": rec,
                "functional": funcs,
                "table_top_z": float(
                    layout["Table"]["default_pos"][2] + layout["Table"]["scale"][2] / 2
                ),
                "layout_file": str(
                    env.seed_manager.seed_info.get(env.env_seeds[0], {}).get("scene_layout", "")
                ),
                "success_at_reset": adapter.check_success(entry),
                "instruction": env.gen_instruction(0),
            }
            (a.output / "report.json").write_text(json.dumps(report, indent=1, default=str))
            print("INSPECT_SEED_DONE", seed, flush=True)
    except Exception:
        traceback.print_exc()
        report["error"] = traceback.format_exc()
        (a.output / "report.json").write_text(json.dumps(report, indent=1, default=str))
        raise
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
