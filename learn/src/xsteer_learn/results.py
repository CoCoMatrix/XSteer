"""Result records (JSON lines) and the summary table.

A record is the benchmark's EpisodeResult plus what the summary needs to group by.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from xsteer.metrics.stats import pair_solved_rate, wilson_ci
from xsteer.schema.result import EpisodeResult


class Record(EpisodeResult):
    platform: str
    track: str
    split: str
    group: str | None = None  # counterfactual group: same group + seed = one pair-solved unit
    condition: str | None = None  # Iterate record condition, Imitate demo source, ...
    steps: int


def write(records: Iterable[Record], path: str | Path) -> None:
    with open(path, "a") as f:
        for record in records:
            f.write(record.model_dump_json() + "\n")


def read(paths: Iterable[str | Path]) -> list[Record]:
    return [
        Record.model_validate_json(line)
        for path in paths
        for line in Path(path).read_text().splitlines()
        if line.strip()
    ]


def summarize(records: list[Record]) -> list[dict]:
    """One row per (system, platform, track, split, condition): success rate with a 95%
    Wilson interval, pair-solved where the split has counterfactual groups, and for
    Iterate the success within the first attempt and within all attempts."""
    cells: dict[tuple, list[Record]] = defaultdict(list)
    for r in records:
        key = (r.system.get("system", "?"), r.platform, r.track, r.split, r.condition or "")
        cells[key].append(r)
    rows = []
    for (system, platform, track, split, condition), rs in sorted(cells.items()):
        n, k = len(rs), sum(r.success for r in rs)
        low, high = wilson_ci(k, n)
        row = {
            "system": system,
            "platform": platform,
            "track": track,
            "split": split,
            "condition": condition,
            "n": n,
            "success": k / n,
            "ci95": (round(low, 3), round(high, 3)),
        }
        trials = [(f"{r.group}|{r.seed}", r.entry_id, r.success) for r in rs if r.group]
        if trials:
            row["pair_solved"] = pair_solved_rate(trials)
        if track == "iterate":
            row["sr@1"] = sum(r.success_at_attempt == 1 for r in rs) / n
        rows.append(row)
    return rows


def to_markdown(rows: list[dict]) -> str:
    if not rows:
        return "(no records)"
    columns = list(dict.fromkeys(key for row in rows for key in row))
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(_cell(row.get(c, "")) for c in columns) + " |")
    return "\n".join(lines)


def _cell(value) -> str:
    if isinstance(value, float):
        return f"{value:.3f}"
    return json.dumps(value) if isinstance(value, tuple) else str(value)
