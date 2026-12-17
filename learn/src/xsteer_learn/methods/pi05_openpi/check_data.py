"""Read-only real-data checks of all ten recipes, including train/serve equality."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .conditioning import inference_state
from .configuration import CONDITIONS, recipe, train_config
from .configuration import SIM_PLATFORMS as PLATFORMS
from .dataset import JOINTS
from .policy import StatefulPolicy
from .train import validate


def native_state(platform, value):
    if platform in ("robotwin", "robodojo"):
        return dict(
            left_joint_pos=value[:6],
            left_gripper=value[6:7],
            right_joint_pos=value[7:13],
            right_gripper=value[13:14],
        )
    if platform == "libero":
        angle = np.linalg.norm(value[3:6])
        xyz = np.zeros(3) if angle < 1e-10 else value[3:6] / angle * np.sin(angle / 2)
        return dict(ee_pose=np.r_[value[:3], np.cos(angle / 2), xyz], gripper_qpos=value[6:8])
    if platform == "robocasa365":
        return dict(
            base_pose=np.r_[value[:3], value[[6, 3, 4, 5]]],
            ee_pose=np.r_[value[7:10], value[[13, 10, 11, 12]]],
            gripper_qpos=value[14:16],
        )
    return dict(left_joint_pos=value[:7], right_joint_pos=value[7:14], waist_joint_pos=value[14:17])


def check(spec, workers):
    dataset, stats, pre, ready = validate(spec, workers)
    try:
        cfg = train_config(spec, "preflight", batch=64)
        declared = cfg.data.create(cfg.assets_dirs, cfg.model)
        if declared.asset_id != spec["platform"] or not declared.use_quantile_norm:
            raise AssertionError("Declared normalization assets differ")
        obs_spec, act_spec = cfg.model.inputs_spec(batch_size=8)
        assert act_spec.shape == (8, spec["action_horizon"], 32)
        assert ("canvas_0_rgb" in obs_spec.images) == (spec["condition"] == "task_canvas")
        probes = np.unique([dataset.ends[1] - 1, len(dataset) // 2, len(dataset) - 1])
        batch = dataset.fetch(probes)
        for pos, value in enumerate(probes):
            ep, t, _, _, end = dataset.locate(value)
            episode = dataset.episodes[ep]
            states, actions = dataset.numeric(ep)
            times = np.minimum(t + episode["shift"] + np.arange(spec["action_horizon"]), end - 1)
            expected = actions[times].copy()
            if spec["platform"] in ("robotwin", "robodojo"):
                expected[:, JOINTS] -= states[t, JOINTS]
            np.testing.assert_array_equal(batch["actions"][pos], expected)
        platform = spec["platform"]
        state = native_state(platform, batch["state"][0])
        np.testing.assert_allclose(inference_state(platform, state), batch["state"][0], atol=2e-5)
        names = {
            "robodojo": ("head", None, None),
            "robotwin": ("head", "left_wrist", "right_wrist"),
            "libero": ("front", "wrist", None),
            "robocasa365": ("left", "wrist", "right"),
            "robocasa_gr1": ("head", None, None),
        }[platform]
        obs = dict(
            platform=platform,
            state=state,
            images={
                name: batch[key][0]
                for key, name in zip(("rgb", "left_wrist", "right_wrist"), names, strict=True)
                if name
            },
            steer=dict(text=dict(level=spec["text_level"], content=str(batch["prompt"][0]))),
        )
        if spec["condition"] == "task_canvas":
            obs["steer"]["canvas"] = dict(image_jpeg=batch["canvas"][0])
        stub = StatefulPolicy.__new__(StatefulPolicy)
        stub.spec = spec
        stub.platform = platform
        serving = pre.observation(stub.batch_from_observation(obs))
        training = pre.observation({k: v[:1] for k, v in batch.items()})
        np.testing.assert_array_equal(serving.tokenized_prompt, training.tokenized_prompt)
        np.testing.assert_allclose(serving.state, training.state, atol=1e-4)
        for key in training.images:
            np.testing.assert_array_equal(serving.images[key], training.images[key])
            np.testing.assert_array_equal(serving.image_masks[key], training.image_masks[key])
        return dict(
            platform=platform,
            condition=spec["condition"],
            passed=True,
            samples=len(dataset),
            episodes=len(dataset.episodes),
            dataset_sha256=ready["dataset_sha256"],
            norm_sha256=ready["norm_sha256"],
        )
    finally:
        dataset.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--platform", choices=(*PLATFORMS, "all"), default="all")
    p.add_argument("--prepared-root", type=Path, required=True)
    p.add_argument("--openpi-root", type=Path, required=True)
    p.add_argument("--base-params", type=Path, required=True)
    p.add_argument("--path-map", action="append", default=[])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--report", type=Path)
    a = p.parse_args()
    if a.workers < 1:
        p.error("workers must be positive")
    results = []
    for platform in PLATFORMS if a.platform == "all" else [a.platform]:
        for condition in CONDITIONS:
            spec = recipe(platform, condition)
            spec.update(
                data_root=str(a.prepared_root / platform),
                openpi_root=str(a.openpi_root),
                base_params=str(a.base_params),
                path_map=a.path_map,
            )
            row = check(spec, a.workers)
            results.append(row)
            print("TRAIN/SERVE PASS", platform, condition, flush=True)
    if a.report:
        if a.report.resolve().is_relative_to(a.prepared_root.resolve()):
            p.error("Report must not be written inside prepared inputs")
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(dict(passed=True, experiments=results), indent=2) + "\n")
    print(f"ALL {len(results)} REAL-DATA CONTRACTS PASS", flush=True)


if __name__ == "__main__":
    main()
