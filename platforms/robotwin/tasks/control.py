"""Run the unchanged mother oracle and inspect matched layout, outside D0."""

import argparse
import importlib
import json
import random
import traceback
from copy import deepcopy
from pathlib import Path

import numpy as np
from PIL import Image

from platforms.robotwin.adapter import RoboTwinAdapter
from platforms.robotwin.variants.instruct.semantic import build

from .catalog import TASKS, UPSTREAM_COMMIT


def run(entry, seed, output):
    import mplib

    output.mkdir(parents=True, exist_ok=False)
    a = RoboTwinAdapter()
    report = dict(
        task_id=entry.entry_id,
        mother=entry.base_task,
        seed=seed,
        upstream_commit=UPSTREAM_COMMIT,
        checker="unchanged native check_success",
        formal_acceptance=False,
        status="failed",
    )
    try:
        a.reset(entry, seed)
        variant_target = a.env.support().get_pose()
        variant_target = np.r_[variant_target.p, variant_target.q]
        variant_qpos = a.env.robot.left_entity.get_qpos().copy()
        variant_camera = a.camera().get_model_matrix().copy()
        mother_pose = np.array(a.env.mother_subject_pose)
        category = a.env.category
        config = deepcopy(a.config)
        attr = next(row[2] for row in TASKS if row[0] == entry.entry_id)
        target_attr = dict(
            flashlight="target_box",
            lobster="basket",
            crab="skillet",
            padlock="pad",
            pepper_mill="pot",
            seashell="basket",
        )[category]
        a.close()
        mother = getattr(importlib.import_module("envs." + entry.base_task), entry.base_task)

        class Control(mother):
            def load_actors(self):
                super().load_actors()
                pose = getattr(self, attr).get_pose()
                self.sampled_subject_pose = np.r_[pose.p, pose.q]

        mplib.set_global_seed(seed)
        random.seed(seed)
        with a.runtime():
            a.env = Control()
            a.env.setup_demo(seed=seed, **config)
            target = getattr(a.env, target_attr).get_pose()
            report["layout_checks"] = dict(
                sampled_subject_pose=bool(np.array_equal(mother_pose, a.env.sampled_subject_pose)),
                settled_target_pose=bool(
                    np.allclose(variant_target, np.r_[target.p, target.q], atol=1e-5)
                ),
                robot_qpos=bool(np.array_equal(variant_qpos, a.env.robot.left_entity.get_qpos())),
                camera=bool(np.array_equal(variant_camera, a.camera().get_model_matrix())),
            )
            report["initial_success"] = bool(a.env.check_success())
            Image.fromarray(a.frame()).save(output / "initial.png")
            a.step(a.noop_action())
            a.env.play_once()
            for _ in range(500):
                a.env.scene.step()
            report["plan_success"] = bool(a.env.plan_success)
            report["native_success"] = bool(a.env.check_success())
            Image.fromarray(a.frame()).save(output / "final.png")
            if (
                all(report["layout_checks"].values())
                and not report["initial_success"]
                and report["plan_success"]
                and report["native_success"]
            ):
                report["status"] = "native_control_smoke_passed"
    except Exception:
        report["error"] = traceback.format_exc()
    finally:
        (output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        a.close()
    print(json.dumps(report, indent=2), flush=True)
    return report["status"] == "native_control_smoke_passed"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", required=True, choices=[e.entry_id for e in build()])
    parser.add_argument("--seed", type=int, default=100000)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.seed not in range(100000, 100020):
        parser.error("Only development seeds 100000–100019 are allowed")
    entry = next(e for e in build() if e.entry_id == args.entry)
    raise SystemExit(0 if run(entry, args.seed, args.output) else 1)


if __name__ == "__main__":
    main()
