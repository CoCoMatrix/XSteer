"""Focused physical coin-selection checks; no robot-policy claim."""

import argparse
import json
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from platforms.robodojo.adapter import RoboDojoAdapter
from platforms.robodojo.variants.instruct.semantic import build_deposit_coin


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--color", choices=("gold", "silver"), default="silver")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {"passed": False, "seed": args.seed, "color": args.color, "stages": [], "cases": []}
    adapter = RoboDojoAdapter()
    entry = build_deposit_coin()[0 if args.color == "gold" else 1]

    def save():
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    def checkpoint(name):
        result = adapter.check_success(entry)
        state = adapter.env.get_task_state()
        assert result == adapter.check_success(entry)
        assert state == adapter.env.get_task_state()
        obs = adapter._observe()
        native = adapter.env.obs_manager.get_obs(env_idx_list=[0])[0]
        error = max(
            int(np.abs(f["color"].astype(int) - native["vision"][k]["color"].astype(int)).max())
            for k, f in obs["vision"].items()
        )
        assert error == 0
        for k, f in obs["vision"].items():
            Image.fromarray(f["color"]).save(args.output / f"{name}_{k}.png")
        report["stages"].append(
            {
                "stage": name,
                "result": result,
                "rgb_max_error": error,
                "coin_poses": {
                    k: np.concatenate(adapter.env._pose(k)).tolist() for k in ("coin0", "coin1")
                },
            }
        )
        save()
        print("COIN_STAGE", name, result, flush=True)
        return result

    try:
        adapter.reset(entry, args.seed)
        from task.RoboDojo.tasks.deposit_coin_semantic import (
            set_fixture,
            settle_fixture,
            slot_pose,
            solve,
        )

        env = adapter.env
        target = env.labels[args.color]
        other = next(k for k in env.labels.values() if k != target)
        assert not checkpoint("initial")["success"]
        initial = adapter.get_state()
        try:
            solve(adapter, entry)
        finally:
            checkpoint("dropped")
        settle_fixture(adapter, 2.0)
        assert checkpoint("persistence")["success"]
        final = adapter.get_state()
        for case in (
            "wrong_coin",
            "both_coins",
            "above_slot",
            "outside_bank",
            "other_displaced",
            "arms_away",
        ):
            adapter.set_state(initial if case in ("wrong_coin", "above_slot") else final)
            if case in ("wrong_coin", "both_coins"):
                set_fixture(env, other, *slot_pose(env))
                settle_fixture(adapter, 3.0)
            elif case == "above_slot":
                set_fixture(env, target, *slot_pose(env, 0.16))
            elif case == "outside_bank":
                set_fixture(env, target, *env._initial[target])
            elif case == "other_displaced":
                p, q = env._pose(other)
                p[0] += 0.05
                set_fixture(env, other, p, q)
            else:
                manager = env.robot_manager
                config = manager.get_robot_by_arm_name("left_arm")
                robot = manager.robot_key[manager.robot_list.index(config)]
                q = robot.data.joint_pos.clone()
                q[0, config.arm_joint_indices[0]] += 0.4
                robot.write_joint_state_to_sim(q, robot.data.joint_vel * 0)
                robot.set_joint_position_target(q)
                env.sim.scene.write_data_to_sim()
            env.sim.sim.forward()
            env.sim.scene.update(0.0)
            result = checkpoint(case)
            assert not result["success"], case
            if case in ("wrong_coin", "both_coins"):
                assert result["rubric"]["coin_inside"][other], case
            report["cases"].append({"case": case, "passed": True})
            save()
        report["passed"] = True
        save()
    except Exception as error:
        report["error"] = repr(error)
        traceback.print_exc()
        save()
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
