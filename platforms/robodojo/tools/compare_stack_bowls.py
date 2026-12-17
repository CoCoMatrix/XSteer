"""Compare independent native and adapter rollouts; write quantitative evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--native", type=Path, required=True)
parser.add_argument("--adapter", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
reports = {
    key: json.loads((path / "result.json").read_text())
    for key, path in [("native", args.native), ("adapter", args.adapter)]
}
for key, default in (("task", "stack_bowls"), ("seed", 0), ("layout_set", 0), ("steps", 75)):
    assert reports["native"].get(key, default) == reports["adapter"].get(key, default), key
assert np.array_equal(np.load(args.native / "actions.npy"), np.load(args.adapter / "actions.npy"))
states = {
    key: np.load(path / "states.npz")
    for key, path in [("native", args.native), ("adapter", args.adapter)]
}
report = {
    "task": reports["native"].get("task", "stack_bowls"),
    "steps": reports["native"]["steps"],
    "action_arrays_equal": True,
    "state_errors": {},
    "image_errors": {},
    "same_buffer_max_error": reports["adapter"]["same_buffer_max_error"],
    "raw_rgba_max_error": reports["adapter"]["raw_rgba_max_error"],
}
assert set(states["native"].files) == set(states["adapter"].files)
for key in states["native"].files:
    a, b = states["native"][key], states["adapter"][key]
    err = float(np.max(np.abs(a - b)))
    report["state_errors"][key] = err
    assert np.allclose(a, b, atol=1e-6, rtol=0), (key, err)
for p in sorted(args.native.glob("[0-9][0-9][0-9]_*.png")):
    a = np.asarray(Image.open(p)).astype(float)
    b = np.asarray(Image.open(args.adapter / p.name)).astype(float)
    d = np.abs(a - b)
    report["image_errors"][p.name] = {
        "mae_8bit": float(d.mean()),
        "p99_8bit": float(np.percentile(d, 99)),
        "max_8bit": float(d.max()),
        "rmse_8bit": float(np.sqrt(np.square(d).mean())),
    }
assert reports["native"]["success"] == reports["adapter"]["success"]
report["native_adapter_success_equal"] = True
report["repeat_reset_max_state_error"] = reports["adapter"]["repeat_reset_max_state_error"]
report["repeat_reset_camera_count"] = reports["adapter"]["repeat_reset_camera_count"]
report["noop_joint_drift_rad"] = reports["adapter"]["noop_joint_drift_rad"]
report["predicate_fixtures"] = reports["adapter"].get("predicate_fixtures", [])
report["scope"] = (
    f"{report['steps']} gentle wrist/gripper actions; fixtures are manual, not solver episodes"
)
(args.output / "comparison.json").write_text(json.dumps(report, indent=2))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

cams = reports["native"].get("cameras", ["cam_head", "cam_left_wrist", "cam_right_wrist"])
index = report["steps"] // 2
fig, axes = plt.subplots(3, len(cams), figsize=(5 * len(cams), 11), squeeze=False)
for j, cam in enumerate(cams):
    a = np.asarray(Image.open(args.native / f"{index:03d}_{cam}.png"))
    b = np.asarray(Image.open(args.adapter / f"{index:03d}_{cam}.png"))
    diff = np.abs(a.astype(float) - b.astype(float))
    for i, data in enumerate((a, b, np.clip(diff * 8, 0, 255).astype(np.uint8))):
        axes[i, j].imshow(data)
        axes[i, j].set_xticks([])
        axes[i, j].set_yticks([])
    axes[0, j].set_title(cam)
    axes[2, j].set_xlabel(f"MAE {diff.mean():.4f}/255; max {diff.max():.0f}/255")
for i, label in enumerate(("Official EvalEnv", "XSteer adapter", "Absolute RGB difference x8")):
    axes[i, 0].set_ylabel(label)
fig.suptitle(
    f"{report['task']}: identical actions, seed {reports['native']['seed']}, frame {index}",
    fontsize=16,
)
fig.tight_layout()
fig.savefig(args.output / "native_vs_adapter.png", dpi=140)
plt.close(fig)
print(json.dumps(report, indent=2))
