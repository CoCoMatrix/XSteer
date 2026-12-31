"""Write one track of an XSteer release file (suites/<platform>/v1.0.json) as a standalone suite.

The runner hashes and reads a single suite file. Export each track once and pass the result as --suite:

    python -m evaluation.export_suite $XSTEER/suites/robotwin/v1.0.json imitate_human robotwin_imitate_human.json
"""
import sys
from pathlib import Path

from xsteer.schema.suite import load_suite


def main(argv=None):
    release, track, out = (argv or sys.argv[1:])
    suite = load_suite(release, track)
    Path(out).write_text(suite.model_dump_json(indent=2) + "\n")
    print(f"{out}: {suite.platform} {track}, {len(suite.entries)} entries")


if __name__ == "__main__":
    main()
