"""Success-rate tables from evaluation runs: per system and split, with Wilson 95% intervals.

Reads results.jsonl of one or more run directories (scripts/evaluate.py output), joins them
with the suite for each entry's split, and prints a markdown table per system. With a frozen
suite only its formal evaluation counts (entries with eval_seeds, on those seeds), and each
table states how many of the planned episodes have a result; results outside the plan are
ignored. An (entry, seed) pair counted twice for one system keeps its first result.

With ``--standard`` it also reads runs of the standard reference suite (``<suite>-standard``,
xsteer/standard.py) and prints a task-level comparison per system: each compared variant next
to its own mother task (success rates, difference), then per split the mean of those paired
differences with a 95% interval from a paired parametric bootstrap. ``--csv`` writes the
task-level rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from xsteer.evaluate import episode_seeds, evaluated_entries, load_suite
from xsteer.metrics import wilson_ci
from xsteer.paths import run_dir
from xsteer.schema.suite import Split, Suite
from xsteer.standard import SUFFIX, compared_variants, standard_id

SPLIT_ORDER = [split.value for split in Split]


def read_results(paths: Sequence[Path]) -> list[dict]:
    rows = []
    for path in paths:
        results = path / "results.jsonl" if path.is_dir() else path
        if not results.exists():
            raise FileNotFoundError(f"no results.jsonl in {path}")
        for line in results.read_text().splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def system_name(row: dict) -> str:
    return " + ".join(f"{part}={name}" for part, name in sorted(row["system"].items()))


def tables(suite: Suite, rows: Sequence[dict], any_suite: bool = False) -> dict[str, dict]:
    """{system: {"splits": {split: [successes, n]}, "planned": int, "counted": int}}.

    Only results produced with this suite version count, unless ``any_suite``: another version
    may use other seeds or step limits for the same entry.
    """
    entries = {entry.entry_id: entry for entry in evaluated_entries(suite)}
    planned = {(e.entry_id, seed) for e in entries.values() for seed in episode_seeds(e)}
    out: dict[str, dict] = {}
    seen: dict[str, set] = defaultdict(set)
    for row in rows:
        if not any_suite and row.get("suite_version") != suite.suite_version:
            continue
        key = (row["entry_id"], row["seed"])
        system = system_name(row)
        if key not in planned or key in seen[system]:
            continue
        seen[system].add(key)
        table = out.setdefault(
            system, {"splits": defaultdict(lambda: [0, 0]), "planned": len(planned), "counted": 0}
        )
        split = entries[row["entry_id"]].split.value
        table["splits"][split][0] += bool(row["success"])
        table["splits"][split][1] += 1
        table["counted"] += 1
    return out


def entry_counts(suite: Suite, rows: Sequence[dict], any_suite: bool = False) -> dict[str, dict]:
    """{system: {entry_id: [successes, n]}} over the suite's planned episodes (as ``tables``)."""
    entries = evaluated_entries(suite)
    planned = {(e.entry_id, seed) for e in entries for seed in episode_seeds(e)}
    out: dict[str, dict] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    seen: dict[str, set] = defaultdict(set)
    for row in rows:
        if not any_suite and row.get("suite_version") != suite.suite_version:
            continue
        key = (row["entry_id"], row["seed"])
        system = system_name(row)
        if key not in planned or key in seen[system]:
            continue
        seen[system].add(key)
        out[system][row["entry_id"]][0] += bool(row["success"])
        out[system][row["entry_id"]][1] += 1
    return out


def paired(
    suite: Suite,
    standard: Suite,
    rows: Sequence[dict],
    standard_rows: Sequence[dict],
    any_suite: bool = False,
) -> dict[str, list[dict]]:
    """{system: one row per compared variant whose mother task is in ``standard``}.

    A row has the variant's and its mother task's [successes, n]; systems are matched by name,
    so the variant and standard runs of one system must use the same --system.
    """
    mothers = {entry.entry_id for entry in evaluated_entries(standard)}
    var = entry_counts(suite, rows, any_suite)
    std = entry_counts(standard, standard_rows, any_suite)
    out: dict[str, list[dict]] = {}
    for system in sorted(set(var) | set(std)):
        table = []
        for entry in compared_variants(suite):
            mother = standard_id(suite.platform, entry.base_task)
            if mother not in mothers:
                continue
            table.append(
                {
                    "variant": entry.entry_id,
                    "split": entry.split.value,
                    "mother": entry.base_task,
                    "variant_counts": list(var.get(system, {}).get(entry.entry_id, [0, 0])),
                    "mother_counts": list(std.get(system, {}).get(mother, [0, 0])),
                }
            )
        out[system] = table
    return out


def _rate(counts: Sequence[int]) -> float | None:
    ok, n = counts
    return ok / n if n else None


def split_summary(table: Sequence[dict], reps: int = 2000, seed: int = 0) -> dict[str, dict]:
    """Per split: mean variant SR, mean mother SR and mean paired difference over the variants
    with results on both sides; the interval redraws every variant and mother from its observed
    rate (paired parametric bootstrap, variants weighted equally)."""
    rng = random.Random(seed)
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in table:
        if row["variant_counts"][1] and row["mother_counts"][1]:
            groups[row["split"]].append(row)
    groups["all"] = [row for split in list(groups) for row in groups[split]]
    out = {}
    for split, items in groups.items():
        if not items:
            continue
        var = [_rate(r["variant_counts"]) for r in items]
        mot = [_rate(r["mother_counts"]) for r in items]
        diffs = []
        for _ in range(reps):
            total = 0.0
            for r in items:
                (vo, vn), (mo, mn) = r["variant_counts"], r["mother_counts"]
                v = sum(rng.random() < vo / vn for _ in range(vn)) / vn
                m = sum(rng.random() < mo / mn for _ in range(mn)) / mn
                total += v - m
            diffs.append(total / len(items))
        diffs.sort()
        out[split] = {
            "variants": len(items),
            "variant_sr": sum(var) / len(var),
            "mother_sr": sum(mot) / len(mot),
            "diff": sum(v - m for v, m in zip(var, mot, strict=True)) / len(items),
            "ci": (diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1]),
        }
    return out


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.1f}%"


def render_paired(platform: str, suite: Suite, results: dict[str, list[dict]]) -> str:
    lines = []
    for system, table in sorted(results.items()):
        lines.append(f"### {platform} {suite.suite_version} vs standard: {system}")
        lines.append("")
        lines.append("| variant | split | mother task | variant SR | mother SR | difference |")
        lines.append("|---|---|---|---|---|---|")
        for row in table:
            v, m = _rate(row["variant_counts"]), _rate(row["mother_counts"])
            diff = "—" if v is None or m is None else f"{100 * (v - m):+.1f}"
            vc, mc = row["variant_counts"], row["mother_counts"]
            lines.append(
                f"| {row['variant']} | {row['split']} | {row['mother']} | "
                f"{_pct(v)} ({vc[0]}/{vc[1]}) | {_pct(m)} ({mc[0]}/{mc[1]}) | {diff} |"
            )
        lines.append("")
        lines.append(
            "| split | variants | mean variant SR | mean mother SR | mean difference | 95% CI |"
        )
        lines.append("|---|---|---|---|---|---|")
        summary = split_summary(table)
        order = sorted(summary, key=lambda s: SPLIT_ORDER.index(s) if s in SPLIT_ORDER else 99)
        for split in order:
            row = summary[split]
            lo, hi = row["ci"]
            label = "**all**" if split == "all" else split
            lines.append(
                f"| {label} | {row['variants']} | {_pct(row['variant_sr'])} | "
                f"{_pct(row['mother_sr'])} | {100 * row['diff']:+.1f} | "
                f"[{100 * lo:+.1f}, {100 * hi:+.1f}] |"
            )
        lines.append("")
    return "\n".join(lines)


def write_csv(path: Path, results: dict[str, list[dict]]) -> None:
    fields = [
        "system",
        "variant",
        "split",
        "mother",
        "variant_success",
        "variant_episodes",
        "variant_sr",
        "mother_success",
        "mother_episodes",
        "mother_sr",
        "difference",
    ]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for system, table in sorted(results.items()):
            for row in table:
                v, m = _rate(row["variant_counts"]), _rate(row["mother_counts"])
                writer.writerow(
                    {
                        "system": system,
                        "variant": row["variant"],
                        "split": row["split"],
                        "mother": row["mother"],
                        "variant_success": row["variant_counts"][0],
                        "variant_episodes": row["variant_counts"][1],
                        "variant_sr": "" if v is None else round(v, 4),
                        "mother_success": row["mother_counts"][0],
                        "mother_episodes": row["mother_counts"][1],
                        "mother_sr": "" if m is None else round(m, 4),
                        "difference": "" if v is None or m is None else round(v - m, 4),
                    }
                )


def render(platform: str, suite: Suite, results: dict[str, dict]) -> str:
    lines = []
    for system, table in sorted(results.items()):
        lines.append(f"### {platform} {suite.suite_version}: {system}")
        lines.append(f"{table['counted']}/{table['planned']} planned episodes have a result")
        lines.append("")
        lines.append("| split | success | episodes | SR | 95% CI |")
        lines.append("|---|---|---|---|---|")
        splits = table["splits"]
        order = sorted(splits, key=lambda s: SPLIT_ORDER.index(s) if s in SPLIT_ORDER else 99)
        total = [0, 0]
        for split in order:
            ok, n = splits[split]
            total[0] += ok
            total[1] += n
            lines.append(_row(split, ok, n))
        lines.append(_row("**all**", *total))
        lines.append("")
    return "\n".join(lines)


def _row(label: str, ok: int, n: int) -> str:
    lo, hi = wilson_ci(ok, n)
    rate = ok / n if n else 0.0
    return f"| {label} | {ok} | {n} | {100 * rate:.1f}% | [{100 * lo:.1f}, {100 * hi:.1f}] |"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform", required=True)
    parser.add_argument(
        "--suite", default="instruct", help="a release track, dev or a path (default: instruct)"
    )
    parser.add_argument("runs", nargs="+", help="run ids (under $XSTEER_OUTPUT/runs) or paths")
    parser.add_argument(
        "--any-suite",
        action="store_true",
        help="also count results made with another suite version (other seeds or step limits)",
    )
    parser.add_argument(
        "--standard",
        nargs="+",
        default=[],
        metavar="RUN",
        help="runs of the standard reference suite: add the task-level comparison",
    )
    parser.add_argument("--standard-suite", help="default: the standard track")
    parser.add_argument("--csv", type=Path, help="with --standard: write the task-level rows")
    args = parser.parse_args(argv)
    suite = load_suite(args.platform, args.suite)
    paths = [_path(r) for r in args.runs]
    rows = read_results(paths)
    results = tables(suite, rows, any_suite=args.any_suite)
    if not results:
        print("no results of this suite's planned episodes in the given runs", file=sys.stderr)
        return 1
    print(render(args.platform, suite, results))
    if args.standard:
        standard = load_suite(args.platform, args.standard_suite or suite.suite_version + SUFFIX)
        standard_rows = read_results([_path(r) for r in args.standard])
        comparison = paired(suite, standard, rows, standard_rows, any_suite=args.any_suite)
        print(render_paired(args.platform, suite, comparison))
        if args.csv:
            write_csv(args.csv, comparison)
    elif args.csv:
        parser.error("--csv needs --standard")
    return 0


def _path(run: str) -> Path:
    return Path(run) if Path(run).exists() else run_dir(run)
