"""Run a trained real-robot pi0.5 checkpoint in a closed loop (minimal example).

    python examples/real_robot/run_policy.py --checkpoint <run>/<step> \
        --prompt "Fold the towel in half." --execute 15

The robot side is yours: implement `Robot.observe()` and `Robot.command()` for your driver.
The policy expects exactly what it was trained on (configuration.REAL_ROBOTS["piper"]):

- images: RGB uint8 from the head, left-wrist and right-wrist cameras, at the recording
  resolution (1280 x 720 here). The policy resizes with padding to 224 x 224 as in training,
  so a different aspect ratio changes the padding the model sees.
- state: 14 values, [left joints 1-6 (rad), left gripper width (m), right joints 1-6 (rad),
  right gripper width (m)], the dataset's `observation.state` order.
- text: the task sentence (condition `task` / `task_canvas`) or the current subtask
  (condition `subtask`); stay close to sentences the model was trained on.

It returns absolute joint targets in the dataset's `action` order (joint deltas are added back
to the state; grippers are clipped to 0-0.08 m).
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from xsteer_learn.methods.pi05_openpi.policy import StatefulPolicy


class Robot:
    """Replace with your robot driver."""

    def observe(self) -> dict:
        """{"head", "left_wrist", "right_wrist"}: HxWx3 uint8 RGB; "state": (14,) float."""
        raise NotImplementedError

    def command(self, joint_targets: np.ndarray) -> None:
        """Send one (14,) absolute joint-target vector; return after one control period."""
        raise NotImplementedError


def observation(platform, frame, prompt, level, canvas_jpeg=None):
    steer = {"text": {"level": level, "content": prompt}}
    if canvas_jpeg is not None:
        steer["canvas"] = {"image_jpeg": canvas_jpeg}
    return {
        "platform": platform,
        "images": {k: frame[k] for k in ("head", "left_wrist", "right_wrist")},
        "state": {"vector": np.asarray(frame["state"], np.float32)},
        "steer": steer,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", required=True, help="final numbered Orbax step directory")
    p.add_argument("--prompt", required=True)
    p.add_argument(
        "--execute",
        type=int,
        default=15,
        help="actions executed from each predicted chunk of 50 before predicting again",
    )
    p.add_argument("--hz", type=float, default=30.0, help="control rate (the recording fps)")
    p.add_argument("--steps", type=int, default=3000)
    a = p.parse_args(argv)

    policy = StatefulPolicy(a.checkpoint, replan_steps=a.execute)
    level = policy.spec["text_level"]  # "task" or "subtask", fixed at training
    robot = Robot()
    period = 1.0 / a.hz
    done = 0
    while done < a.steps:
        obs = observation(policy.platform, robot.observe(), a.prompt, level)
        for action in policy.act(obs):  # `execute` absolute targets
            start = time.monotonic()
            robot.command(action["vector"])
            time.sleep(max(0.0, period - (time.monotonic() - start)))
            done += 1


if __name__ == "__main__":
    main()
