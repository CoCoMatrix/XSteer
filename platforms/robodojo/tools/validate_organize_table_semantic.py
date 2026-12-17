"""Physical fixtures for ordered desk organization; no robot-policy claim."""

import argparse
import faulthandler
import json
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

from platforms.robodojo.adapter import RoboDojoAdapter
from platforms.robodojo.tasks._table_order import ITEMS
from platforms.robodojo.variants.instruct.semantic import build_organize_table


def plain(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", default=0, type=int)
    parser.add_argument("--order", choices=("a", "b"), default="a")
    parser.add_argument("--negatives", action="store_true")
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = {
        "passed": False,
        "seed": args.seed,
        "scope": "physical state fixtures",
        "stages": [],
        "cases": [],
    }
    entry = build_organize_table()[0 if args.order == "a" else 1]
    report["entry_id"] = entry.entry_id
    adapter = RoboDojoAdapter()
    faulthandler.enable()
    faulthandler.dump_traceback_later(180, repeat=True)

    def save():
        (args.output / "report.json").write_text(json.dumps(report, default=plain, indent=2) + "\n")

    def checkpoint(stage):
        env = adapter.env
        result = adapter.check_success(entry)
        before = env.get_task_state()
        assert result == adapter.check_success(entry)
        assert before == env.get_task_state(), "Queries mutated history"
        item = {
            "stage": stage,
            "result": result,
            "native_checks": {
                k: [env.reward_manager.check_once(c, 0) for c in env._checks[k]] for k in ITEMS
            },
            "supported": {k: env._supported(k) for k in ITEMS},
            "poses": {k: env._pose(k) for k in env._records},
        }
        obs = adapter._observe()
        native = env.obs_manager.get_obs(env_idx_list=[0])[0]
        error = max(
            int(
                np.abs(
                    frame["color"].astype(int) - native["vision"][camera]["color"].astype(int)
                ).max()
            )
            for camera, frame in obs["vision"].items()
        )
        assert error == 0
        item["same_buffer_rgb_max_error"] = error
        for camera, frame in obs["vision"].items():
            Image.fromarray(frame["color"]).save(args.output / f"{stage}_{camera}.png")
        report["stages"].append(item)
        save()
        print("TABLE_STAGE", stage, json.dumps(result, default=plain), flush=True)
        return result

    try:
        adapter.reset(entry, args.seed)
        assert not checkpoint("initial")["success"]
        from task.RoboDojo.tasks.organize_table_semantic import (
            set_fixture,
            settle_fixture,
            solve,
            target_pose,
        )

        env = adapter.env
        report["targets"] = {k: target_pose(env, k) for k in ITEMS}
        initial = adapter.get_state()
        if not args.inspect_only:
            try:
                solve(adapter, entry)
            finally:
                checkpoint("placed")
            settle_fixture(adapter, 2.0)
            assert checkpoint("persistence")["success"]
            final = adapter.get_state()
            if args.negatives:
                for case in (
                    "reverse",
                    "simultaneous",
                    "missing_alarm",
                    "alarm_off_cabinet",
                    "keyboard_in_air",
                    "mouse_wrong_orientation",
                    "arms_away",
                ):
                    adapter.set_state(
                        initial if case in ("reverse", "simultaneous", "missing_alarm") else final
                    )
                    if case in ("reverse", "simultaneous", "missing_alarm"):
                        order = env.item_order[::-1] if case == "reverse" else env.item_order
                        for k in order:
                            if case == "missing_alarm" and k == "alarm":
                                continue
                            set_fixture(env, k, *target_pose(env, k))
                            if case != "simultaneous":
                                settle_fixture(adapter)
                        settle_fixture(adapter)
                    elif case == "arms_away":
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
                    else:
                        k = {
                            "alarm_off_cabinet": "alarm",
                            "keyboard_in_air": "keyboard",
                            "mouse_wrong_orientation": "mouse",
                        }[case]
                        p, q = env._pose(k)
                        if case == "alarm_off_cabinet":
                            p[0] += 0.25
                        elif case == "keyboard_in_air":
                            p[2] += 0.10
                        else:
                            q = np.array([1.0, 0, 0, 0])
                        set_fixture(env, k, p, q)
                        env.sim.sim.forward()
                        env.sim.scene.update(0.0)
                    result = checkpoint(case)
                    passed = not result["success"]
                    if case in ("reverse", "simultaneous"):
                        passed &= all(result["rubric"]["item_placed"].values())
                        passed &= not result["rubric"]["order_valid"]
                    report["cases"].append({"case": case, "passed": passed})
                    save()
                    assert passed, (case, result)
        report["passed"] = True
        save()
        print("TABLE_VALIDATION_PASSED", flush=True)
    except Exception as error:
        report["error"] = repr(error)
        traceback.print_exc()
        save()
    finally:
        faulthandler.cancel_dump_traceback_later()
        adapter.close()


if __name__ == "__main__":
    main()
