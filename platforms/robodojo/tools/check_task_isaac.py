"""Run the unmodified XSteer task checker with explicit Isaac shutdown.

Isaac fast shutdown can force exit status 0; the supervising process therefore
returns the verified check_task summary status, not the simulator exit status.
All remaining flags are forwarded to xsteer.check_task.main.
"""

import argparse
import faulthandler
import json
import subprocess
import sys
import traceback
from pathlib import Path


def child(argv):
    from platforms.robodojo.adapter import RoboDojoAdapter
    from xsteer import check_task

    adapter = RoboDojoAdapter()
    check_task._load_adapter = lambda platform: adapter
    faulthandler.enable()
    faulthandler.dump_traceback_later(180, repeat=True)
    try:
        return check_task.main(["--platform", "robodojo", *argv])
    except Exception:
        traceback.print_exc()
        raise
    finally:
        faulthandler.cancel_dump_traceback_later()
        adapter.close()


def main():
    argv = sys.argv[1:]
    if argv and argv[0] == "--child":
        return child(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("--output", required=True, type=Path)
    args, _ = parser.parse_known_args(argv)
    report = args.output / "summary.json"
    if report.exists():
        raise FileExistsError("Choose a fresh output directory; do not reuse a previous report")
    process = subprocess.run([sys.executable, "-u", __file__, "--child", *argv], check=False)
    if not report.exists():
        print(f"No task-check report produced (child exit {process.returncode})", file=sys.stderr)
        return 1
    from PIL import Image

    with Image.open(args.output / "review.jpg") as review:
        review.verify()
    summary = json.loads(report.read_text())
    passed = summary.get("passed") is True and bool(summary.get("entries"))
    print(f"TASK_CHECK_VERIFIED passed={passed} child_exit={process.returncode}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
