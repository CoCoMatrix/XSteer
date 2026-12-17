"""Replay a recorded end-to-end episode: re-render its video or re-run its actions.

    python scripts/e2e_replay.py $XSTEER_OUTPUT/runs/<run>/replay/<entry>__<seed> --video out.mp4
    python scripts/e2e_replay.py $XSTEER_OUTPUT/runs/<run>/replay/<entry>__<seed> --rerun

Run it in the platform's simulator environment. The episode is reset to its (entry, seed) from
meta.json (suite entries from suites/<platform>/<suite>.json, native tasks by name); --video
renders the recorded physical states (MuJoCo platforms), --rerun re-executes the recorded native
actions from the first snapshot and prints how far the physics drifted from the recording.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xsteer.agents.e2e_replay import load, render_video, rerun  # noqa: E402
from xsteer.check_task import _load_adapter  # noqa: E402
from xsteer.evaluate import load_suite, native_entries  # noqa: E402
from xsteer.interface.policy_eval import load_policy_io  # noqa: E402


def find_entry(platform: str, entry_id: str, seed: int, suite: str):
    prefix = f"{platform}-native-"
    if entry_id.startswith(prefix):
        return native_entries(platform, [entry_id[len(prefix) :]], seed + 1)[0]
    entry = next((e for e in load_suite(platform, suite).entries if e.entry_id == entry_id), None)
    if entry is None:
        raise SystemExit(f"{entry_id} is not in suites/{platform}/{suite}.json")
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_dir", type=Path)
    parser.add_argument("--suite", default="dev")
    parser.add_argument("--video", type=Path, help="write an mp4 of the recorded episode")
    parser.add_argument("--every", type=int, default=3, help="control steps per video frame")
    parser.add_argument("--rerun", action="store_true", help="re-execute the native actions")
    args = parser.parse_args(argv)
    if not args.video and not args.rerun:
        parser.error("give --video and/or --rerun")

    meta, steps = load(args.replay_dir)
    entry = find_entry(meta["platform"], meta["entry_id"], int(meta["seed"]), args.suite)
    adapter = _load_adapter(meta["platform"])
    report: dict = {"entry": meta["entry_id"], "seed": meta["seed"], "steps": len(steps["step"])}
    if args.video:
        adapter.reset(entry, int(meta["seed"]))
        io = load_policy_io(adapter)
        report["video"] = str(render_video(adapter, io, args.replay_dir, args.video, args.every))
    if args.rerun:
        adapter.reset(entry, int(meta["seed"]))
        report["rerun"] = rerun(adapter, entry, args.replay_dir)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
