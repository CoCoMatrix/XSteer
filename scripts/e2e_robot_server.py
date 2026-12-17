"""Start the end-to-end robot server for one (entry, seed), in the platform's simulator env.

    python scripts/e2e_robot_server.py --platform robocasa365 --entry <ID> --seed 0 \
        --workspace /tmp/ep --max-steps 1000 --port 18000 --system claude-opus-5-5

The agent's tool layer posts robot commands to http://127.0.0.1:<port>/robot (see
xsteer/agents/robot_http.py). When the episode ends, the result is appended to
$XSTEER_OUTPUT/runs/<run_id>/results.jsonl and the command log stays next to it. The server
keeps answering ("episode over") until it is stopped.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from xsteer.agents.e2e_harness import DEFAULT_MAX_CALLS, ORIENTATIONS, E2EConfig, RobotSession
from xsteer.agents.robot_http import append_result, make_server, set_aside
from xsteer.check_task import _load_adapter
from xsteer.evaluate import _git_commit, load_suite, native_entries
from xsteer.interface.policy_eval import to_result
from xsteer.paths import run_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--suite", default="dev")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--entry", metavar="ID")
    target.add_argument("--native-task", metavar="TASK")
    parser.add_argument("--seed", type=int, help="default: the entry's first seed")
    parser.add_argument("--workspace", type=Path, required=True, help="the agent's directory")
    parser.add_argument("--max-information-calls", type=int)
    parser.add_argument("--max-steps", type=int, help="control steps (policy budget)")
    parser.add_argument(
        "--max-commands",
        type=int,
        help=f"default: scaled with the task's native step limit ({DEFAULT_MAX_CALLS} without one)",
    )
    parser.add_argument(
        "--motion-scale",
        type=float,
        help="control steps = this x the task's native step limit (overrides --max-steps)",
    )
    parser.add_argument(
        "--max-ee-speed",
        type=float,
        help="m/s: walk move_eef targets there at most this fast (default: jump)",
    )
    parser.add_argument(
        "--ee-accel", type=float, default=0.0, help="s to reach --max-ee-speed (default 0)"
    )
    parser.add_argument(
        "--ik-guard",
        type=float,
        help="rad: largest joint change per control step before a move stops (RoboDojo)",
    )
    parser.add_argument(
        "--step-slack", type=float, default=0.0, help="m accepted beyond the 0.10 m move limit"
    )
    parser.add_argument(
        "--finish-rules",
        action="store_true",
        help="tell the model what success requires of the robot at the end (arms home etc.)",
    )
    parser.add_argument(
        "--command-scale",
        type=float,
        default=1.0,
        help="multiplies the task-scaled command budget (ignored with --max-commands)",
    )
    parser.add_argument(
        "--orientation",
        choices=ORIENTATIONS,
        default="axes",
        help="how the gripper orientation is shown and commanded (default: axes)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--token", default=os.environ.get("XSTEER_ROBOT_TOKEN"))
    parser.add_argument("--system", default="e2e", help="model name for the results")
    parser.add_argument("--run-id", default=time.strftime("e2e-%Y%m%d-%H%M%S"))
    parser.add_argument("--output", type=Path, help="default: $XSTEER_OUTPUT/runs/<run_id>")
    parser.add_argument(
        "--no-replay", action="store_true", help="do not record <output>/replay/<entry>__<seed>/"
    )
    parser.add_argument(
        "--defer-result",
        type=Path,
        metavar="FILE",
        help="write the result row to FILE instead of results.jsonl; scripts/e2e_run.py adds the "
        "model's cost (known only once the CLI exits) and appends it",
    )
    parser.add_argument(
        "--recovery-case", type=Path, help="Private reviewed first-failure manifest"
    )
    parser.add_argument("--history-condition", choices=("with", "without"))
    args = parser.parse_args(argv)
    if bool(args.recovery_case) != bool(args.history_condition):
        parser.error("use --recovery-case together with --history-condition")

    if args.native_task:
        seed = args.seed if args.seed is not None else 0
        suite_version = "native"
        entry = native_entries(args.platform, [args.native_task], seed + 1)[0]
    else:
        suite = load_suite(args.platform, args.suite)
        entry = next((e for e in suite.entries if e.entry_id == args.entry), None)
        if entry is None:
            parser.error(f"unknown entry {args.entry!r}")
        seed = args.seed if args.seed is not None else entry.seeds[0]
        suite_version = suite.suite_version

    output = args.output or run_dir(args.run_id)
    log_path = output / "commands" / f"{entry.entry_id}__{seed}.jsonl"
    replay_dir = None if args.no_replay else output / "replay" / f"{entry.entry_id}__{seed}"
    video_path = output / "videos" / f"{entry.entry_id}__{seed}.mp4"
    for earlier in (log_path, log_path.with_suffix(".outcome.json"), replay_dir, video_path):
        if earlier is not None:
            set_aside(earlier)
    session = RobotSession(
        _load_adapter(args.platform),
        entry,
        seed,
        args.workspace,
        E2EConfig(
            max_steps=args.max_steps,
            max_commands=args.max_commands,
            max_information_calls=args.max_information_calls,
            motion_scale=args.motion_scale,
            command_scale=args.command_scale,
            max_ee_speed=args.max_ee_speed,
            ee_accel_s=args.ee_accel,
            ik_guard_rad=args.ik_guard,
            step_slack_m=args.step_slack,
            finish_rules=args.finish_rules,
            orientation=args.orientation,
        ),
        log_path=log_path,
        replay_dir=replay_dir,
    )
    session.start(recovery_case=args.recovery_case, history_condition=args.history_condition)

    def write_result(done: RobotSession) -> None:
        done.close_replay()
        result = to_result(
            done.outcome,
            run_id=args.run_id,
            suite_version=suite_version,
            entry=entry,
            seed=seed,
            system={"e2e": args.system},
            git_commit=_git_commit(),
            command_log_uri=str(log_path),
        )
        # What the result row leaves out, for scripts/e2e_report.py: why the episode ended,
        # when it first succeeded and how much of the budget it used.
        outcome = {
            **getattr(done, "recovery_protocol", {}),
            "success": done.outcome.success,
            **done.outcome.evaluation,
            "finish_reason": done.record.finish_reason,
            "rubric": done.outcome.rubric,
            "steps": done.outcome.steps,
            "max_steps": done.config.max_steps,
            "robot_commands": done.commands_used,
            "max_commands": done.config.max_commands,
            "orientation": done.config.orientation,
            "max_ee_speed": done.config.max_ee_speed,
            "max_ee_turn_deg_s": done.config.max_ee_turn_deg_s,
            "ee_accel_s": done.config.ee_accel_s,
            "ik_guard_rad": done.config.ik_guard_rad,
            "step_slack_m": done.config.step_slack_m,
            "finish_rule": done.finish_rule,
            "wall_s": done.outcome.wall_s,
            "obstacle_contacts": done.obstacle_summary,
            "diagnostics": done.diagnostics,  # task diagnostics, not part of success or progress
        }
        log_path.with_suffix(".outcome.json").write_text(
            json.dumps(outcome, indent=1, default=str), encoding="utf-8"
        )
        if args.defer_result:
            args.defer_result.parent.mkdir(parents=True, exist_ok=True)
            args.defer_result.write_text(result.model_dump_json() + "\n", encoding="utf-8")
        else:
            append_result(output / "results.jsonl", result.model_dump_json())
        print(
            json.dumps({"finished": done.record.finish_reason, "success": result.success}),
            flush=True,
        )

    def render(done: RobotSession) -> dict:
        from xsteer.agents.e2e_replay import render_video

        if replay_dir is None:
            return {"skipped": "no replay data (--no-replay)"}
        started = time.monotonic()
        if done.replay.video is not None:
            video_path.parent.mkdir(parents=True, exist_ok=True)
            (replay_dir / "rollout.mp4").replace(video_path)
            path = video_path
        else:
            path = render_video(done.adapter, done.io, replay_dir, video_path)
        return {"video": str(path), "seconds": round(time.monotonic() - started, 1)}

    server = make_server(
        session, args.host, args.port, args.token, on_finish=write_result, on_video=render
    )
    print(
        json.dumps(
            {
                "ready": f"http://{args.host}:{server.server_port}",
                "entry": entry.entry_id,
                "seed": seed,
                "max_commands": session.config.max_commands,
                "max_steps": session.config.max_steps,
                "native_step_limit": session.native_step_limit,
                "orientation": session.config.orientation,
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
