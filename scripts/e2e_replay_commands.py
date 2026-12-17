"""Replay logged end-to-end episodes, check them against the log, and record dense trajectories.

    python scripts/e2e_replay_commands.py check  <run dir> [<run dir> ...] [--entry ID]
        [--json out.json]
    python scripts/e2e_replay_commands.py record <run dir> --out <raw root> [--entry ID]
        [--every 25]

A run directory is one system's directory of scripts/e2e_batch.py (results.jsonl, commands/).
Run it in that platform's simulator environment. Follows LEAF's scripts/lerobot_replay.py.

Why an exact replay is possible: the robot server owns the simulator and the model changes it
only through robot commands, which commands/<entry>__<seed>.jsonl logs with their arguments in
order. The replay re-issues them through a fresh RobotSession with the episode's budgets and
orientation format (from <entry>__<seed>.outcome.json), compares every logged reply (accepted
or not, arrived, end-effector positions, gripper openings) and the final success / progress
with the replayed ones. Only episodes whose code has not changed since the run are replayed:
the files that decide the motion (xsteer/agents/e2e_harness.py, xsteer/interface,
platforms/<p>) must equal
those of the result's git commit, otherwise the episode is reported as code_changed (--force
replays it anyway).

Record mode stores frame t = (observation before action t, action t):
- every control step (adapter.step) with the native action the harness sent (RoboDojo: the
  16-value ee action at 25 Hz; RoboTwin: the 14-value qpos target of one take_action);
- on RoboTwin also every --every physics steps inside a take_action (250 Hz physics; 25 -> one
  frame per 0.1 s of simulated time), with the same qpos target as action, so the video is not
  just one frame per command.
Per episode it writes <raw root>/<platform>/<batch>/<system>/<entry>__<seed>/:
  <camera>.mp4        RGB H.264 (crf 12), one per camera, one frame per row of frames.npz
  frames.npz          per frame: state vectors, action, command index, phase (0 command motion,
                      1 hold after finish), sim step
  annotation.json     entry, system, result, rubric, finish reason, obstacle contacts, cost and
                      every robot command with its frame span and reply
  replay.json         the fidelity check of this episode
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xsteer.agents.e2e_harness import E2EConfig, RobotSession  # noqa: E402
from xsteer.check_task import _load_adapter  # noqa: E402
from xsteer.evaluate import load_suite  # noqa: E402

POS_TOL_M = 1e-4
GRIP_TOL = 2e-3
PHASES = {"command": 0, "finish": 1}
SCHEMA = "xsteer-e2e-replay-1"


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def code_changed(commit: str, platform: str) -> list[str]:
    """Files deciding the motion that differ between the run's commit and the working tree."""
    # What moves the robot: the harness, the policy interface and the platform. The CLI
    # launcher, MCP tools and HTTP layer only carry commands and are not compared.
    paths = [
        "xsteer/agents/e2e_harness.py",
        "xsteer/agents/orientation.py",
        "xsteer/interface",
        f"platforms/{platform}",
    ]
    out = subprocess.run(
        ["git", "diff", "--name-only", commit, "--", *paths],
        cwd=REPO, capture_output=True, text=True,
    )  # fmt: skip
    if out.returncode != 0:
        return [f"unknown commit {commit}"]
    return [line for line in out.stdout.splitlines() if line.strip()]


def arm_states(reply: dict) -> dict:
    state = reply.get("state") or {}
    if "ee_position_m" in state:
        return {"main": state}
    return {arm: s for arm, s in state.items() if isinstance(s, dict)}


def compare(logged: dict, replayed: dict) -> list[str]:
    issues = []
    for key in ("ok", "arrived"):
        if logged.get(key) != replayed.get(key):
            issues.append(f"{key}: logged {logged.get(key)} replayed {replayed.get(key)}")
    a, b = arm_states(logged), arm_states(replayed)
    for arm, sa in a.items():
        sb = b.get(arm)
        if sb is None:
            issues.append(f"{arm}: missing in replay")
            continue
        gap = float(np.linalg.norm(np.subtract(sa["ee_position_m"], sb["ee_position_m"])))
        if gap > POS_TOL_M:
            issues.append(f"{arm} ee position off by {gap * 1000:.2f} mm")
        if abs(sa.get("gripper_opening", 0) - sb.get("gripper_opening", 0)) > GRIP_TOL:
            issues.append(
                f"{arm} gripper {sa.get('gripper_opening')} vs {sb.get('gripper_opening')}"
            )
    return issues


class Recorder:
    """Captures (o_t, a_t) around adapter.step (and RoboTwin physics sub-steps)."""

    def __init__(self, session: RobotSession, platform: str, every: int):
        self.session, self.platform, self.every = session, platform, every
        self.frames: list[dict] = []
        self.images: dict[str, list[np.ndarray]] = {}
        self.command = 0
        self.phase = PHASES["command"]
        self.sim_step = 0
        adapter = session.adapter
        original = adapter.step

        def step(action):
            action = np.asarray(action, dtype=np.float64)
            self.capture(session._native, action)
            if platform == "robotwin" and every > 0:
                return self._robotwin_step(original, action)
            out = original(action)
            self.sim_step += 1
            return out

        adapter.step = step

    def _robotwin_step(self, original, action):
        scene = self.session.adapter.env.scene
        inner = scene.step
        count = [0]

        def hooked():
            inner()
            count[0] += 1
            self.sim_step += 1
            if count[0] % self.every == 0:
                self.capture(self.session.adapter._policy_obs(), action)

        scene.step = hooked
        try:
            return original(action)
        finally:
            scene.step = inner

    def state_vector(self, std: dict) -> dict[str, np.ndarray]:
        io = self.session.io
        out = {}
        for arm in self.session.arms:
            key = self.session._key
            for name in ("joint_pos", "ee_pose"):
                value = std["state"].get(key(arm, name))
                if value is not None:
                    out[f"{arm}.{name}"] = np.asarray(value, np.float64)
        measured = getattr(io, "measured_gripper", None)
        grip = measured() if callable(measured) else {}
        for arm in self.session.arms:
            value = grip.get(arm, std["state"].get(self.session._key(arm, "gripper"), [np.nan]))
            out[f"{arm}.gripper"] = np.atleast_1d(np.asarray(value, np.float64))
        return out

    def capture(self, native, action: np.ndarray) -> None:
        std = self.session.io.standard_observation(native)
        for camera, image in std["images"].items():
            self.images.setdefault(camera, []).append(np.asarray(image, np.uint8))
        row = self.state_vector(std)
        row.update(
            action=action, command=np.int64(self.command), phase=np.int64(self.phase),
            sim_step=np.int64(self.sim_step),
        )  # fmt: skip
        self.frames.append(row)

    def write(self, out: Path, fps: float) -> None:
        out.mkdir(parents=True, exist_ok=True)
        keys = self.frames[0].keys() if self.frames else []
        np.savez_compressed(
            out / "frames.npz", **{k: np.stack([f[k] for f in self.frames]) for k in keys}
        )
        for camera, frames in self.images.items():
            h, w = frames[0].shape[:2]
            proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "12",
                 "-pix_fmt", "yuv444p", str(out / f"{camera}.mp4")],
                stdin=subprocess.PIPE,
            )  # fmt: skip
            for frame in frames:
                proc.stdin.write(np.ascontiguousarray(frame[..., :3]).tobytes())
            proc.stdin.close()
            proc.wait()


def replay_episode(run_dir: Path, row: dict, platform: str, args, record_root: Path | None):
    entry_id, seed = row["entry_id"], int(row["seed"])
    stem = run_dir / "commands" / f"{entry_id}__{seed}"
    log = load_jsonl(stem.with_suffix(".jsonl"))
    outcome_path = stem.with_suffix(".outcome.json")
    outcome = json.loads(outcome_path.read_text()) if outcome_path.exists() else {}
    report = {"entry": entry_id, "seed": seed, "system": row["system"], "schema": SCHEMA}
    if record_root is not None:
        done = record_root / platform / run_dir.parent.name / run_dir.name / f"{entry_id}__{seed}"
        if (done / "replay.json").exists() and (done / "annotation.json").exists():
            return {**json.loads((done / "replay.json").read_text()), "recorded": str(done)}
    changed = code_changed(row.get("git_commit", "HEAD"), platform)
    report["code_changed"] = changed
    if changed and not args.force:
        report["status"] = "skipped: code changed since the run"
        return report
    entry = next(e for e in load_suite(platform, row.get("suite_version", "dev")).entries
                 if e.entry_id == entry_id)  # fmt: skip
    config = E2EConfig(
        max_steps=outcome.get("max_steps"),
        max_commands=outcome.get("max_commands"),
        orientation=outcome.get("orientation", "axes"),
        max_ee_speed=outcome.get("max_ee_speed"),
        max_ee_turn_deg_s=outcome.get("max_ee_turn_deg_s", 90.0),
        ee_accel_s=outcome.get("ee_accel_s", 0.0),
        ik_guard_rad=outcome.get("ik_guard_rad"),
        step_slack_m=outcome.get("step_slack_m", 0.0),
        finish_rules=bool(outcome.get("finish_rule")),
    )
    session = RobotSession(_load_adapter(platform), entry, seed, tempfile.mkdtemp(), config)
    recorder = None
    if record_root is not None:
        recorder = Recorder(session, platform, args.every)
    session.start()
    mismatches, spans = [], []
    for index, record in enumerate(log):
        if record["command"] == "start":
            continue
        if recorder is not None:
            recorder.command = index
            recorder.phase = PHASES[
                "finish" if record["command"] in ("finish", "done", "give_up") else "command"
            ]
        first = len(recorder.frames) if recorder else None
        reply = session.handle({"command": record["command"], "args": record["args"]})
        issues = compare(record["reply"], reply) if record["command"] != "finish" else []
        if issues:
            mismatches.append(
                {"command_index": index, "command": record["command"], "issues": issues}
            )
        if recorder is not None:
            spans.append({
                "command_index": index, "command": record["command"], "args": record["args"],
                "frame_start": first, "frame_end": len(recorder.frames),
                "reply": {k: record["reply"].get(k) for k in
                          ("ok", "arrived", "error", "stopped_from_target", "reach_limit")},
                "obstacle_contacts": record.get("obstacle_contacts"),
            })  # fmt: skip
        if session.finished:
            break
    replayed = session.outcome
    result_issues = []
    if replayed is None:
        result_issues.append("episode did not finish in the replay")
    else:
        if bool(replayed.success) != bool(row["success"]):
            result_issues.append(f"success: logged {row['success']} replayed {replayed.success}")
        if row.get("progress") is not None and replayed.progress is not None:
            if abs(float(row["progress"]) - float(replayed.progress)) > 1e-6:
                result_issues.append(
                    f"progress: logged {row['progress']} replayed {replayed.progress}"
                )
    report.update(
        commands=len(log) - 1,
        # Re-measured with the current PolicyIO, so it can differ from the logged summary
        # when the contact accounting changed after the run.
        obstacle_contacts_replayed=session.obstacle_summary,
        mismatching_commands=len(mismatches),
        mismatches=mismatches[:20],
        result_issues=result_issues,
        status="match" if not mismatches and not result_issues else "mismatch",
    )
    if recorder is not None and recorder.frames:
        out = record_root / platform / run_dir.parent.name / run_dir.name / f"{entry_id}__{seed}"
        fps = 250.0 / args.every if platform == "robotwin" and args.every > 0 else 25.0
        recorder.write(out, fps)
        annotation = {
            "schema": SCHEMA,
            "platform": platform,
            "batch": run_dir.parent.name,
            "system": row["system"],
            "entry_id": entry_id,
            "seed": seed,
            "split": entry.split,
            "task": entry.task,
            "base_task": entry.base_task,
            "instruction": entry.instruction,
            "success": row["success"],
            "progress": row.get("progress"),
            "cost": row.get("cost"),
            "git_commit": row.get("git_commit"),
            "finish_reason": outcome.get("finish_reason"),
            "rubric": outcome.get("rubric"),
            "obstacle_contacts": outcome.get("obstacle_contacts"),
            "orientation": config.orientation,
            "fps": fps,
            "frames": len(recorder.frames),
            "cameras": sorted(recorder.images),
            "action_space": "robotwin qpos (14)" if platform == "robotwin" else "robodojo ee (16)",
            "commands": spans,
        }
        (out / "annotation.json").write_text(json.dumps(annotation, indent=1, default=str))
        (out / "replay.json").write_text(json.dumps(report, indent=1, default=str))
        report["recorded"] = str(out)
    close = getattr(session.adapter, "close", None)
    if callable(close):
        close()
    return report


def platform_of(run_dir: Path, rows: list[dict]) -> str:
    entry = rows[0]["entry_id"]
    return "robotwin" if entry.startswith(("RT-", "DB-")) else "robodojo"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("mode", choices=("check", "record"))
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--entry", action="append", help="only these entries")
    parser.add_argument(
        "--out", type=Path, help="record: raw root (episodes already there are kept)"
    )
    parser.add_argument("--every", type=int, default=25, help="RoboTwin physics steps per frame")
    parser.add_argument("--force", action="store_true", help="replay even if the code changed")
    parser.add_argument("--json", type=Path, help="write all reports here")
    args = parser.parse_args(argv)
    if args.mode == "record" and args.out is None:
        parser.error("record needs --out")
    reports = []
    for run_dir in args.runs:
        rows = load_jsonl(run_dir / "results.jsonl")
        rows = [r for r in rows if not args.entry or r["entry_id"] in args.entry]
        if not rows:
            continue
        platform = platform_of(run_dir, rows)
        for row in rows:
            try:
                report = replay_episode(
                    run_dir, row, platform, args, args.out if args.mode == "record" else None
                )
            # One broken episode (e.g. out of GPU memory) must not stop the rest.
            except Exception as exc:
                report = {"entry": row["entry_id"], "system": row["system"],
                          "status": f"error: {type(exc).__name__}: {exc}"}  # fmt: skip
            reports.append(report)
            keys = (
                "entry",
                "system",
                "status",
                "mismatching_commands",
                "result_issues",
                "recorded",
            )
            print(json.dumps({k: report.get(k) for k in keys}, default=str), flush=True)
    if args.json:
        args.json.write_text(json.dumps(reports, indent=1, default=str))
    return 0 if all(r.get("status") == "match" for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
