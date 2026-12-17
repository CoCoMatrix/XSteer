"""Summarize result files into one table.

python scripts/report.py runs/*.jsonl
"""

from __future__ import annotations

import argparse

from xsteer_learn.results import read, summarize, to_markdown


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("files", nargs="+")
    print(to_markdown(summarize(read(p.parse_args().files))))


if __name__ == "__main__":
    main()
