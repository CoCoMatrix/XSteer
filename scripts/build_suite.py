"""Build a suite from platforms/<platform>/variants/.

By default this rebuilds suites/<platform>/dev.json, which can change at any time. With --track it
freezes a new track of the release file suites/<platform>/v1.0.json: instruct (the variants) or
standard (their unmodified official mother tasks, xsteer/standard.py). A frozen track is never
overwritten.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from xsteer.schema.suite import RELEASE, add_track
from xsteer.standard import SUFFIX, build_standard_suite
from xsteer.suite_builder import build_suite

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--track", choices=("instruct", "standard"), help="freeze into the release")
    args = parser.parse_args()

    if args.track is None:
        suite = build_suite(args.platform, "dev")
        out = ROOT / "suites" / args.platform / "dev.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(suite.model_dump_json(indent=2, exclude_none=True) + "\n")
    else:
        if args.track == "standard":
            suite = build_standard_suite(args.platform, RELEASE + SUFFIX)
        else:
            suite = build_suite(args.platform, RELEASE)
        out = ROOT / "suites" / args.platform / f"{RELEASE}.json"
        try:
            add_track(out, args.track, suite)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
    print(f"wrote {out.relative_to(ROOT)} ({len(suite.entries)} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
