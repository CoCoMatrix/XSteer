"""Iterate track: a second attempt (B) that sees the agent's own first attempt (A).

The frozen roster is xsteer/tracks/iterate_roster.json: 140 instances (28 tasks, 5 each) on RoboTwin
and RoboCasa365. Each instance pairs an archived A with one frozen, resampled B start, run in
three memory modes (short, full, cross_attempt). scripts/iterate.py runs them; this module holds
the roster, the archive checks, and the B-start check (`python -m xsteer.tracks.iterate`).
Spec and run guide: docs/specs/iterate.md.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "xsteer" / "tracks" / "iterate_roster.json"
MODES = ("short", "full", "cross_attempt")


def load(path: Path):
    return json.loads(Path(path).read_text())


def manifest() -> dict:
    return load(MANIFEST)


def instances(instance: str | None = None, platform: str | None = None) -> list[dict]:
    return [
        row
        for row in manifest()["instances"]
        if (not instance or instance == row["key"])
        and (not platform or platform == row["platform"])
    ]


def environment(row: dict, inputs: Path) -> dict[str, str]:
    """Where the RoboCasa365 Iterate tasks find their private inputs (docs/specs/iterate.md,
    Inputs): demonstration-derived states for the instance's profile, and native origin proofs."""
    if row["platform"] != "robocasa365":
        return {}
    assets = inputs / "assets"
    return {
        "XSTEER_ITERATE_ASSETS": str(assets / row["profile"]),
        "XSTEER_ITERATE_PROOFS": str(assets / "origin_proofs"),
    }


def accepted(output: Path, row: dict, mode: str, pinned: dict | None = None) -> bool:
    """Check one finished episode against the frozen protocol; return its final success."""
    pinned = pinned or manifest()
    ep = load(output / "agent" / row["key"] / "episode.json")
    outcome = load(output / "commands" / (row["key"] + ".outcome.json"))
    replay = load(output / "replay" / row["key"] / "meta.json")
    h = ep["harness"]
    if (
        ep.get("invalid")
        or ep.get("error")
        or h.get("errors")
        or h["exit_code"]
        or h.get("timed_out")
    ):
        raise RuntimeError(f"Engineering interruption in {output}")
    if (replay["max_steps"], replay["max_commands"]) != (row["max_steps"], row["max_commands"]):
        raise ValueError(f"Physical budget mismatch in {output}")
    expected = (f"codex-cli {pinned['codex']}", pinned["model"], pinned["effort"], "chatgpt")
    if (h["cli_version"], h["model"], h["effort"], h["auth"]) != expected:
        raise ValueError(f"CLI configuration mismatch in {output}")
    if (
        outcome["final_success"] is not replay["final_success"]
        or outcome["final_success"] is not ep["result_row"]["final_success"]
    ):
        raise ValueError(f"Terminal score mismatch in {output}")
    if mode != "A":
        memory = ep["memory"]
        if memory["memory_mode"] != mode or memory["previous_history_available"] != (
            mode == "cross_attempt"
        ):
            raise ValueError(f"Memory binding mismatch in {output}")
    return outcome["final_success"]


def check_reset(key: str, inputs: Path) -> None:
    """Start the real robot session at the frozen B start and read its first observation,
    without starting an agent. Run in the platform's simulator environment."""
    from xsteer.agents.e2e_harness import E2EConfig, RobotSession
    from xsteer.check_task import _load_adapter
    from xsteer.evaluate import load_suite

    (row,) = instances(key)
    entry = next(
        e for e in load_suite(row["platform"], row["suite"]).entries if e.entry_id == row["task"]
    )
    spec = load(inputs / key / "case.json")
    spec["source"] = str(inputs / key / "A")
    if "camera_snapshot" in spec:
        spec["camera_snapshot"] = str(inputs / key / "cameras")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "case.json"
        path.write_text(json.dumps(spec))
        workspace = Path(tmp) / "obs-root"
        workspace.mkdir()
        robot = RobotSession(
            _load_adapter(row["platform"]),
            entry,
            int(row["seed"]),
            workspace,
            E2EConfig(
                max_steps=None,
                max_commands=int(row["max_commands"]),
                motion_scale=float(row["scale"]),
                orientation="axes",
            ),
        )
        robot.start(recovery_case=path, history_condition="without")
        state = load(workspace / "obs/s00000_start_state.json")
        if (
            state["budget_left"]["motion_steps"] != int(row["max_steps"])
            or not state["images"]
            or (workspace / "history").exists()
        ):
            raise ValueError(f"Bad initial state for {key}")
        print(key, "ready")


def preflight(key: str) -> None:
    """Load the real adapter and the instance's suite entry, without a model."""
    from xsteer.check_task import _load_adapter
    from xsteer.evaluate import load_suite

    (row,) = instances(key)
    _load_adapter(row["platform"])
    suite = load_suite(row["platform"], row["suite"])
    if not any(e.entry_id == row["task"] for e in suite.entries):
        raise ValueError(f"{row['task']} is not in the {row['platform']} {row['suite']} suite")
    print(key, "loads")


if __name__ == "__main__":
    # python -m xsteer.tracks.iterate {check-reset,preflight} <instance> <inputs>
    if len(sys.argv) != 4 or sys.argv[1] not in ("check-reset", "preflight"):
        sys.exit(
            "usage: python -m xsteer.tracks.iterate {check-reset,preflight} <instance> <inputs>"
        )
    if sys.argv[1] == "preflight":
        preflight(sys.argv[2])
    else:
        check_reset(sys.argv[2], Path(sys.argv[3]).resolve())
