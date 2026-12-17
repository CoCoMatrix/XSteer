"""Convert the previous episode's native encoder frames into a Long-WAM B request."""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, required=True, help="B policy reset seed")
    parser.add_argument("--condition", choices=("warm", "persistent"), required=True)
    parser.add_argument(
        "--terminal-frame",
        type=Path,
        help="Native post-action encoder frame (.npy), required for persistent",
    )
    args = parser.parse_args()
    record = json.loads(args.record.read_text())
    n = int(record["control_steps"])
    if n < 1:
        parser.error("empty A trajectory")
    persistent = args.condition == "persistent"
    if persistent and not args.terminal_frame:
        parser.error("persistent requires the actual post-action frame")
    steps = (
        sorted([0, (n + 1) // 2, max(0, n + 1 - 8), n])
        if persistent
        else list(range(max(0, n - 48), n))
    )
    frames = []
    stamps = []
    for step in steps:
        if step == n:
            frames.append(np.load(args.terminal_frame, allow_pickle=False))
        else:
            p = args.root / record["history"]["model_inputs"] / f"{step:06}.npz"
            with np.load(p, allow_pickle=False) as data:
                if int(data["control_step"]) != step:
                    raise ValueError(f"Incorrect observation at {step}")
                frames.append(data["encoder_frame"])
                stamps.append(int(data["recorded_ns"]))
    with np.load(args.root / record["history"]["executed_actions"], allow_pickle=False) as f:
        times = np.r_[0.0, f["simulation_seconds"]][steps]
    args.output.mkdir(parents=True, exist_ok=False)
    bundle = args.output / "frames.npz"
    fields = {} if persistent else {"recorded_ns": stamps}
    np.savez_compressed(bundle, frames=frames, steps=steps, simulation_seconds=times, **fields)
    (args.output / "request.json").write_text(
        json.dumps(
            dict(bundle=str(bundle.resolve()), seed=args.seed, instruction=record["instruction"]),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
