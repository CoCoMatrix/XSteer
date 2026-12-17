"""Summarise end-to-end runs: success, pair-solved, cost and control diagnostics.

    python scripts/e2e_report.py $XSTEER_OUTPUT/runs/pilot-1126 [more run dirs ...] \
        --out $XSTEER_OUTPUT/runs/pilot-1126/report

A run directory is one with a results.jsonl (as scripts/e2e_run.py writes it); a batch
directory (scripts/e2e_batch.py) holds one per system and is searched one level down. Rows of
the same (system, entry, seed) keep the last one. Entries are looked up in
suites/<platform>/<suite>.json for their split and counterfactual group. Needs no simulator.

Tables (Markdown on stdout, plus summary.json and summary.md under --out):
- per platform x system x split: episodes, success rate with Wilson 95% interval, pair-solved
  (counterfactual groups with every member run on that seed; solved = all succeeded),
  one-sided success share (successes whose group-mates all failed), mean rubric progress,
  dollars and dollars per success;
- per platform x system: how episodes ended (model finish / budget used up / runner),
  success held at finish, finish claimed without success, median model turns, robot commands,
  tokens and minutes; move_eef diagnostics from the command logs (not arrived, rejected,
  reach_limit); obstacle contacts on tasks with obstacles (clear / gripper first / arm only).
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xsteer.interface.policy_eval import EpisodeOutcome  # noqa: E402
from xsteer.metrics.stats import one_sided_success_share, wilson_ci  # noqa: E402

PLATFORMS = ("robodojo", "robotwin", "robocasa365", "libero", "robocasa_gr1")
SPLIT_ORDER = (
    "standard", "semantic", "spatial", "rebind", "motion", "composition", "novel", "native"
)  # fmt: skip


def load_entries(suite: str) -> dict[str, dict]:
    entries = {}
    for platform in PLATFORMS:
        path = REPO / "suites" / platform / f"{suite}.json"
        if path.exists():
            for entry in json.loads(path.read_text())["entries"]:
                entries[entry["entry_id"]] = entry
    return entries


def native_entry(entry_id: str) -> dict | None:
    """Unmodified platform tasks (`<platform>-native-<task>`, parity runs such as LIBERO-10):
    reported under a `native` split, without counterfactual groups."""
    platform, sep, _ = entry_id.partition("-native-")
    if not sep or platform not in PLATFORMS:
        return None
    return {"platform": platform, "split": "native", "counterfactual_group": None}


def run_dirs(paths: list[Path]) -> list[Path]:
    found = []
    for path in paths:
        if (path / "results.jsonl").exists():
            found.append(path)
        else:
            found += sorted(p.parent for p in path.glob("*/results.jsonl"))
    return found


def system_name(row: dict) -> str:
    system = row.get("system") or {}
    return system.get("e2e") or ",".join(f"{k}={v}" for k, v in sorted(system.items()))


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def command_stats(log: Path) -> dict[str, int]:
    stats = defaultdict(int)
    if not log.exists():
        return stats
    for line in log.read_text().splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        reply = record.get("reply") or {}
        if record.get("command") == "move_eef":
            stats["move_eef"] += 1
            if reply.get("ok") is False:
                stats["rejected"] += 1
            elif reply.get("arrived") is False:
                stats["not_arrived"] += 1
            if reply.get("reach_limit"):
                stats["reach_limit"] += 1
        elif reply.get("ok") is False:
            stats["other_rejected"] += 1
    return stats


def obstacle_kind(summary: dict | None) -> str | None:
    """How an episode touched the task's obstacles (None: no obstacles or not recorded).

    clear: no contact; gripper: the first contact involves the gripper end or the carried
    object, which the model steers; arm only: only links 1-5 ever touched, which IK places.
    """
    if not summary or not summary.get("has_obstacles"):
        return None
    if summary.get("first_command") is None:
        return "clear"
    parts = set(summary.get("steps_by_part") or {})
    if parts == {"arm"}:
        return "arm only"
    if set(summary.get("first_parts") or []) & {"gripper", "object"}:
        return "gripper"
    return "arm first"


def collect(paths: list[Path], entries: dict[str, dict]) -> list[dict]:
    episodes: dict[tuple, dict] = {}
    for directory in run_dirs(paths):
        for line in (directory / "results.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            entry = entries.get(row["entry_id"]) or native_entry(row["entry_id"])
            if entry is None:
                print(f"skip {row['entry_id']}: not in the suite", file=sys.stderr)
                continue
            stem = directory / "commands" / f"{row['entry_id']}__{row['seed']}"
            outcome = read_json(stem.with_suffix(".outcome.json")) or {}
            cost = row.get("cost") or {}
            episode = {
                "platform": entry["platform"],
                "system": system_name(row),
                "split": entry["split"],
                "entry": row["entry_id"],
                "seed": int(row["seed"]),
                "group": entry.get("counterfactual_group"),
                "success": bool(row["success"]),
                # Recomputed from the rubric: batches run 2026-11-28 logged a progress that
                # counted the success_without_finish verdict as one of the task's checks.
                "progress": (
                    EpisodeOutcome(success=False, rubric=outcome["rubric"], steps=0).progress
                    if outcome.get("rubric")
                    else row.get("progress")
                ),
                "usd": float(cost.get("usd") or 0.0),
                "turns": int(cost.get("calls") or 0),
                "input_tokens": int(cost.get("input_tokens") or 0),
                "output_tokens": int(cost.get("output_tokens") or 0),
                "minutes": float(cost.get("wall_s") or 0.0) / 60,
                "finish_reason": outcome.get("finish_reason"),
                "success_at_finish": (outcome.get("rubric") or {}).get("success_at_finish"),
                "success_without_finish": (outcome.get("rubric") or {}).get(
                    "success_without_finish"
                ),
                "robot_commands": outcome.get("robot_commands"),
                "max_commands": outcome.get("max_commands"),
                "commands": dict(command_stats(stem.with_suffix(".jsonl"))),
                "obstacle": obstacle_kind(outcome.get("obstacle_contacts")),
                "run_dir": str(directory),
            }
            key = (episode["system"], episode["entry"], episode["seed"])
            episodes[key] = episode
    return list(episodes.values())


def pair_solved(episodes: list[dict], entries: dict[str, dict]) -> tuple[int, int]:
    """(solved, complete) counterfactual units: a group on one seed with every member run."""
    members = defaultdict(set)
    for entry in entries.values():
        if entry.get("counterfactual_group"):
            members[entry["counterfactual_group"]].add(entry["entry_id"])
    runs = defaultdict(dict)
    for ep in episodes:
        if ep["group"]:
            runs[(ep["group"], ep["seed"])][ep["entry"]] = ep["success"]
    complete = [r for (g, _), r in runs.items() if set(r) == members[g] and len(r) > 1]
    return sum(all(r.values()) for r in complete), len(complete)


def median(values: list[float]) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def end_kind(reason: str | None) -> str:
    reason = reason or ""
    if "used up" in reason or "platform ended" in reason:
        return "budget"
    if "without finish" in reason:
        return "runner"
    return "finish" if reason else "unknown"


def split_rows(episodes: list[dict], entries: dict[str, dict]) -> list[dict]:
    cells = defaultdict(list)
    for ep in episodes:
        cells[(ep["platform"], ep["system"], ep["split"])].append(ep)
        cells[(ep["platform"], ep["system"], "all")].append(ep)
    rows = []
    order = {s: i for i, s in enumerate((*SPLIT_ORDER, "all"))}
    for (platform, system, split), eps in sorted(
        cells.items(), key=lambda kv: (kv[0][0], kv[0][1], order.get(kv[0][2], 99))
    ):
        n, k = len(eps), sum(ep["success"] for ep in eps)
        low, high = wilson_ci(k, n)
        solved, complete = pair_solved(eps, entries)
        trials = [
            (f"{ep['group']}@{ep['seed']}", ep["entry"], ep["success"]) for ep in eps if ep["group"]
        ]
        progress = [ep["progress"] for ep in eps if ep["progress"] is not None]
        usd = sum(ep["usd"] for ep in eps)
        # RoboDojo: successes if the final arms-home / grippers-open checks are let off.
        lenient = [ep["success_without_finish"] for ep in eps]
        rows.append(
            {
                "platform": platform,
                "system": system,
                "split": split,
                "n": n,
                "successes": k,
                "success_rate": k / n,
                "ci95": [low, high],
                "pair_solved": solved,
                "pair_units": complete,
                "one_sided_share": one_sided_success_share(trials) if trials and k else None,
                "mean_progress": statistics.mean(progress) if progress else None,
                "successes_without_finish": (
                    sum(bool(x) for x in lenient) if all(x is not None for x in lenient) else None
                ),
                "usd": usd,
                "usd_per_success": usd / k if k and usd else None,
            }
        )
    return rows


def system_rows(episodes: list[dict]) -> list[dict]:
    cells = defaultdict(list)
    for ep in episodes:
        cells[(ep["platform"], ep["system"])].append(ep)
    rows = []
    for (platform, system), eps in sorted(cells.items()):
        ends = defaultdict(int)
        for ep in eps:
            ends[end_kind(ep["finish_reason"])] += 1
        commands = defaultdict(int)
        for ep in eps:
            for key, value in ep["commands"].items():
                commands[key] += value
        moves = commands.get("move_eef", 0)
        succeeded = [ep for ep in eps if ep["success"] and ep["success_at_finish"] is not None]
        finished = [ep for ep in eps if end_kind(ep["finish_reason"]) == "finish"]
        rows.append(
            {
                "platform": platform,
                "system": system,
                "n": len(eps),
                "ended_by": dict(ends),
                "held_at_finish": (
                    sum(bool(ep["success_at_finish"]) for ep in succeeded) / len(succeeded)
                    if succeeded
                    else None
                ),
                "finish_without_success": (
                    sum(not ep["success"] for ep in finished) / len(finished) if finished else None
                ),
                "median_turns": median([ep["turns"] for ep in eps]),
                "median_robot_commands": median([ep["robot_commands"] for ep in eps]),
                "median_command_budget_used": median(
                    [
                        ep["robot_commands"] / ep["max_commands"]
                        for ep in eps
                        if ep["robot_commands"] is not None and ep["max_commands"]
                    ]
                ),
                "median_input_tokens": median([ep["input_tokens"] for ep in eps]),
                "median_output_tokens": median([ep["output_tokens"] for ep in eps]),
                "median_minutes": median([ep["minutes"] for ep in eps]),
                "usd": sum(ep["usd"] for ep in eps),
                "move_eef": moves,
                "not_arrived_share": commands.get("not_arrived", 0) / moves if moves else None,
                "rejected_share": commands.get("rejected", 0) / moves if moves else None,
                "reach_limit": commands.get("reach_limit", 0),
                "obstacle": dict(Counter(ep["obstacle"] for ep in eps if ep["obstacle"])),
            }
        )
    return rows


def pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.0f}%"


def num(value: float | None, digits: int = 0) -> str:
    if value is None:
        return "–"
    return f"{value:,.{digits}f}"


def markdown(splits: list[dict], systems: list[dict]) -> str:
    lines = [
        "## Success by split",
        "",
        "| platform | system | split | n | success | 95% CI | pair-solved | one-sided | "
        "progress | w/o finish | $ | $/success |",
        "|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for r in splits:
        pair = f"{r['pair_solved']}/{r['pair_units']}" if r["pair_units"] else "–"
        loose = r.get("successes_without_finish")
        loose = "–" if loose is None else f"{loose} ({pct(loose / r['n'])})"
        lines.append(
            f"| {r['platform']} | {r['system']} | {r['split']} | {r['n']} | "
            f"{r['successes']} ({pct(r['success_rate'])}) | "
            f"{pct(r['ci95'][0])}–{pct(r['ci95'][1])} | {pair} | {pct(r['one_sided_share'])} | "
            f"{num(r['mean_progress'], 2)} | {loose} | {num(r['usd'], 2)} | "
            f"{num(r['usd_per_success'], 2)} |"
        )
    lines += [
        "",
        "## How episodes went",
        "",
        "| platform | system | n | ended by | held at finish | finish w/o success | turns | "
        "robot cmds | budget used | in tok | out tok | min | move_eef | not arrived | "
        "rejected | reach_limit | obstacle |",
        "|---|---|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|",
    ]
    for r in systems:
        ends = ", ".join(f"{k} {v}" for k, v in sorted(r["ended_by"].items()))
        lines.append(
            f"| {r['platform']} | {r['system']} | {r['n']} | {ends} | "
            f"{pct(r['held_at_finish'])} | {pct(r['finish_without_success'])} | "
            f"{num(r['median_turns'])} | {num(r['median_robot_commands'])} | "
            f"{pct(r['median_command_budget_used'])} | {num(r['median_input_tokens'])} | "
            f"{num(r['median_output_tokens'])} | {num(r['median_minutes'], 1)} | {r['move_eef']} | "
            f"{pct(r['not_arrived_share'])} | {pct(r['rejected_share'])} | {r['reach_limit']} | "
            f"{', '.join(f'{k} {v}' for k, v in sorted(r['obstacle'].items())) or '–'} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("runs", nargs="+", type=Path, help="run or batch directories")
    parser.add_argument("--suite", default="dev")
    parser.add_argument("--out", type=Path, help="write summary.json and summary.md here")
    args = parser.parse_args(argv)

    entries = load_entries(args.suite)
    episodes = collect(args.runs, entries)
    if not episodes:
        print("no results found", file=sys.stderr)
        return 1
    splits, systems = split_rows(episodes, entries), system_rows(episodes)
    text = markdown(splits, systems)
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "summary.md").write_text(text)
        summary = {"splits": splits, "systems": systems, "episodes": episodes}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
