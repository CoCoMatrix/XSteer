"""Isaac negative fixtures for semantic sorting; no fabricated task events."""

import argparse
import faulthandler
import json
import traceback
from pathlib import Path

from PIL import Image

from platforms.robodojo.adapter import RoboDojoAdapter
from platforms.robodojo.variants.instruct.semantic import build_classify_objects as build


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "scope": "physical state fixtures, not robot episodes", "cases": []}
    faulthandler.enable()
    faulthandler.dump_traceback_later(180, repeat=True)
    adapter = RoboDojoAdapter()
    try:
        entry = build()[0]
        adapter.reset(entry, 0)
        initial = adapter.get_state()
        from task.RoboDojo.tasks.classify_objects_semantic import place_fixture

        for case in ("missing_object", "wrong_order", "simultaneous", "mixed_baskets"):
            adapter.set_state(initial)
            env = adapter.env
            order = (
                tuple(reversed(env.category_order)) if case == "wrong_order" else env.category_order
            )
            mapping = {"pen": "basket0", "action_camera": "basket1", "toy_car": "basket2"}
            for category in order:
                labels = sorted(
                    label for label, r in env._records.items() if r["category"] == category
                )
                if case == "mixed_baskets" and category != "pen":
                    continue
                for slot, label in enumerate(labels):
                    if case == "missing_object" and label == "cat0_2":
                        continue
                    basket = f"basket{slot}" if case == "mixed_baskets" else mapping[category]
                    place_fixture(
                        adapter,
                        label,
                        basket,
                        slot,
                        len(labels),
                        settle_steps=0 if case == "simultaneous" else 45,
                    )
            if case == "simultaneous":
                for _ in range(60):
                    adapter.step(adapter.noop_action())
            result = adapter.check_success(entry)
            assert not result["success"], (case, result)
            if case == "missing_object":
                assert result["rubric"]["order_valid"]
                assert not result["rubric"]["category_complete"]["toy_car"]
            else:
                assert not result["rubric"]["order_valid"], (case, result)
            history = env.get_task_state()
            for _ in range(20):
                assert adapter.check_success(entry) == result
            assert env.get_task_state() == history
            assert not bool(env.reward_manager.get_reward()[0] > 0.999)
            Image.fromarray(adapter.frame()).save(args.output / f"{case}.png")
            report["cases"].append(
                {"case": case, "result": result, "events": history["history"]["events"]}
            )
            (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
            print("NEGATIVE_PASSED", case, json.dumps(result), flush=True)
        adapter.set_state(initial)
        assert adapter.env.placement_history.events == []
        assert not adapter.check_success(entry)["success"]
        report["snapshot_reset_history_empty"] = True
        report["passed"] = True
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print("ALL_NEGATIVES_PASSED", flush=True)
    except Exception as error:
        report["error"] = repr(error)
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        traceback.print_exc()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        adapter.close()


if __name__ == "__main__":
    main()
