"""Run many end-to-end episodes: systems x suite entries x seeds, one process per episode.

    python scripts/e2e_batch.py --platform robodojo --batch pilot-1126 --jobs 4 \
        --system claude_code:claude-opus-5-5:high --system codex:gpt-6.2-sol:high \
        --split semantic --split spatial

A system is harness:model:effort[:orientation] (orientation: axes by default, rpy, quat).
Each system writes to its own run directory, $XSTEER_OUTPUT/runs/<batch>/<system tag>/, laid out
as scripts/e2e_run.py lays out one run (results.jsonl, commands/, agent/). Episodes whose
(entry, seed) already has a row in that results.jsonl are skipped, so the same command resumes
an interrupted batch. Every launch and exit is appended to <batch>/batch.jsonl; each episode's
console output goes to <batch>/logs/.

With --archive DIR (e.g. shared storage), every finished episode is copied to
DIR/<platform>/<batch>/<system tag>/ (agent workspace, command log, outcome, results.jsonl),
and its agent directory, the bulk of it (camera images, CLI transcripts), is then removed
locally once the copy checks out; command logs and results stay local for
scripts/e2e_report.py. --archive-only copies what an earlier run finished and exits.

--gpus 0,1,2 spreads episodes over those GPUs (CUDA_VISIBLE_DEVICES per episode, the
least-loaded GPU first); --jobs still caps the total.

Run it in the platform's simulator environment. Episodes are interleaved across systems so that
rate limits spread out; --per-system caps how many episodes of one system run at once.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from xsteer.evaluate import load_suite  # noqa: E402
from xsteer.paths import run_dir  # noqa: E402

HARNESSES = ("claude_code", "codex")
ORIENTATIONS = ("axes", "rpy", "quat")


@dataclass(frozen=True)
class System:
    harness: str
    model: str
    effort: str
    orientation: str = "axes"

    @classmethod
    def parse(cls, text: str) -> System:
        parts = text.split(":")
        if len(parts) not in (3, 4) or parts[0] not in HARNESSES:
            raise ValueError(f"system {text!r} must be harness:model:effort[:orientation]")
        if len(parts) == 4 and parts[3] not in ORIENTATIONS:
            raise ValueError(f"orientation must be one of {ORIENTATIONS}")
        return cls(*parts)

    @property
    def tag(self) -> str:
        """Directory name; the same string e2e_run.py records as the result's system."""
        base = f"{self.harness}:{self.model}:{self.effort}"
        return base if self.orientation == "axes" else f"{base}:{self.orientation}"

    @property
    def dirname(self) -> str:
        return self.tag.replace(":", "__")


@dataclass(frozen=True)
class Episode:
    system: System
    entry: str
    seed: int


def plan(args, systems: list[System]) -> list[Episode]:
    suite = load_suite(args.platform, args.suite)
    entries = [
        e
        for e in suite.entries
        if (not args.split or e.split in args.split)
        and (not args.entry or e.entry_id in args.entry)
    ]
    if args.entry:
        missing = set(args.entry) - {e.entry_id for e in entries}
        if missing:
            raise SystemExit(f"unknown or filtered-out entries: {sorted(missing)}")
    first = args.skip_seeds
    last = None if args.seeds is None else first + args.seeds
    pairs = [(e.entry_id, seed) for e in entries for seed in e.seeds[first:last]]
    # Interleave systems: episode i of every system before episode i + 1 of any.
    return [Episode(system, entry, seed) for entry, seed in pairs for system in systems]


def available_gb() -> float:
    """MemAvailable of the machine (/proc/meminfo), in GB."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 1048576
    return float("inf")


_memory_lock = threading.Lock()


def wait_for_memory(min_free_gb: float) -> None:
    """Hold an episode start until enough memory is free (one waiter at a time, so a burst of
    starts cannot all pass on the same reading), then let the new episode load first."""
    if min_free_gb <= 0:
        return
    with _memory_lock:
        while available_gb() < min_free_gb:
            time.sleep(30)
        time.sleep(20)  # the robot server takes this long to load its scene


def done_pairs(output: Path) -> set[tuple[str, int]]:
    path = output / "results.jsonl"
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            done.add((row["entry_id"], int(row["seed"])))
    return done


def running_pairs(run_id: str) -> set[tuple[str, int]]:
    """(entry, seed) of live scripts/e2e_run.py processes writing to run_id (another scheduler's
    episodes, e.g. ones left running when the scheduler before this one was stopped)."""
    pairs = set()
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = cmdline.read_bytes().decode(errors="replace").split("\0")
        except OSError:
            continue
        if not any(a.endswith("e2e_run.py") for a in argv) or "--run-id" not in argv:
            continue
        opt = {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
        if opt.get("--run-id") == run_id and "--entry" in opt and "--seed" in opt:
            pairs.add((opt["--entry"], int(opt["--seed"])))
    return pairs


def _files(root: Path) -> dict[str, int]:
    return {str(p.relative_to(root)): p.stat().st_size for p in root.rglob("*") if p.is_file()}


def archive_episode(output: Path, archive: Path, entry: str, seed: int) -> bool:
    """Copy one finished episode to the archive; drop its local agent directory if it matches."""
    archive.mkdir(parents=True, exist_ok=True)
    (archive / "commands").mkdir(exist_ok=True)
    for path in (output / "commands").glob(f"{entry}__{seed}.*"):
        shutil.copy2(path, archive / "commands" / path.name)
    if (output / "results.jsonl").exists():
        shutil.copy2(output / "results.jsonl", archive / "results.jsonl")
    local = output / "agent" / f"{entry}__{seed}"
    if not local.exists():
        return True
    remote = archive / "agent" / local.name
    shutil.copytree(local, remote, dirs_exist_ok=True)
    if _files(local) != _files(remote):
        return False
    shutil.rmtree(local)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--platform", required=True)
    parser.add_argument("--suite", default="dev")
    parser.add_argument("--batch", required=True, help="batch id: $XSTEER_OUTPUT/runs/<batch>")
    parser.add_argument("--system", action="append", required=True, help="repeatable")
    parser.add_argument("--split", action="append", help="repeatable; default: all splits")
    parser.add_argument("--entry", action="append", help="repeatable; default: all entries")
    parser.add_argument(
        "--seeds", type=int, help="N seeds of each entry, after --skip-seeds; default: all"
    )
    parser.add_argument(
        "--skip-seeds", type=int, default=0, help="skip the first K seeds of each entry (default 0)"
    )
    parser.add_argument("--jobs", type=int, default=4, help="episodes at once")
    parser.add_argument("--per-system", type=int, help="episodes of one system at once")
    parser.add_argument("--gpus", help="comma-separated GPU ids to spread episodes over")
    parser.add_argument(
        "--stagger",
        type=float,
        default=0.0,
        help="seconds between episode launches (spreads simulator start-up load)",
    )
    parser.add_argument("--timeout", type=float, default=3600, help="seconds for each CLI")
    parser.add_argument(
        "--retry-wait",
        type=float,
        default=900,
        help="seconds to wait before retrying an episode the provider refused (usage limit)",
    )
    parser.add_argument("--retries", type=int, default=24, help="retries per refused episode")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    parser.add_argument(
        "--archive", type=Path, help="copy finished episodes under DIR/<platform>/<batch>/"
    )
    parser.add_argument(
        "--archive-only", action="store_true", help="archive finished episodes and exit"
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=0.0,
        help="start an episode only when this much memory is available (other batches share it)",
    )
    parser.add_argument(
        "--skip-running",
        action="store_true",
        help="also skip episodes another e2e_run.py process is running now (restart, no drain)",
    )
    parser.add_argument(
        "--limit-file",
        type=Path,
        help="file holding the number of episodes of this batch's systems that may run at once; "
        "read before every launch, so a scheduler can change it while the batch runs (use with "
        "a large --jobs). Missing or unreadable: no launches",
    )
    parser.add_argument(
        "e2e_args", nargs="*", help="after --: extra arguments for scripts/e2e_run.py"
    )
    args = parser.parse_args(argv)
    try:
        systems = list(dict.fromkeys(System.parse(s) for s in args.system))
    except ValueError as err:
        parser.error(str(err))
    if args.jobs < 1 or (args.per_system is not None and args.per_system < 1):
        parser.error("--jobs and --per-system must be positive")

    root = run_dir(args.batch)
    outputs = {s: root / s.dirname for s in systems}
    archives = (
        {s: args.archive / args.platform / args.batch / s.dirname for s in systems}
        if args.archive
        else {}
    )
    if args.archive_only:
        if not args.archive:
            parser.error("--archive-only needs --archive")
        for s in systems:
            for entry, seed in sorted(done_pairs(outputs[s])):
                ok = archive_episode(outputs[s], archives[s], entry, seed)
                print(f"{s.tag} {entry} {seed}: {'archived' if ok else 'COPY MISMATCH, kept'}")
        return 0
    episodes = plan(args, systems)
    done = {s: done_pairs(outputs[s]) for s in systems}
    if args.skip_running:
        for s in systems:
            done[s] |= running_pairs(f"{args.batch}/{s.dirname}")
    todo = [ep for ep in episodes if (ep.entry, ep.seed) not in done[ep.system]]
    print(
        json.dumps(
            {
                "batch": str(root),
                "planned": len(episodes),
                "already_done": len(episodes) - len(todo),
                "to_run": len(todo),
                "per_system": dict(Counter(ep.system.tag for ep in todo)),
            }
        ),
        flush=True,
    )
    if args.dry_run:
        for ep in todo:
            print(f"{ep.system.tag}\t{ep.entry}\t{ep.seed}")
        return 0
    if not todo:
        return 0

    (root / "logs").mkdir(parents=True, exist_ok=True)
    journal = root / "batch.jsonl"
    lock = threading.Lock()
    slots = {s: threading.Semaphore(args.per_system or args.jobs) for s in systems}
    counts = Counter()
    launch = {"next": 0.0}

    def wait_turn() -> None:
        if args.stagger <= 0:
            return
        with lock:
            now = time.monotonic()
            start = max(now, launch["next"])
            launch["next"] = start + args.stagger
        time.sleep(start - now)

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()] if args.gpus else []
    gpu_load = Counter({g: 0 for g in gpus})

    def take_gpu() -> str | None:
        if not gpus:
            return None
        with lock:
            gpu = min(gpus, key=lambda g: gpu_load[g])
            gpu_load[gpu] += 1
        return gpu

    def free_gpu(gpu: str | None) -> None:
        if gpu is not None:
            with lock:
                gpu_load[gpu] -= 1

    def note(event: dict) -> None:
        event["t"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        with lock, journal.open("a") as stream:
            stream.write(json.dumps(event) + "\n")

    active: set[tuple[str, str, int]] = set()  # episodes this process has past the limit gate

    def wait_limit(ep: Episode) -> None:
        """Hold the launch while the limit file allows no more episodes. Episodes other
        schedulers left running on the same run directories count too."""
        if not args.limit_file:
            return
        while True:
            try:
                limit = int(args.limit_file.read_text().split()[0])
            except (OSError, ValueError, IndexError):
                limit = 0
            with lock:
                others = 0
                for s in systems:
                    mine = {(e, sd) for tag, e, sd in active if tag == s.tag}
                    others += len(running_pairs(f"{args.batch}/{s.dirname}") - mine)
                if len(active) + others < limit:
                    active.add((ep.system.tag, ep.entry, ep.seed))
                    return
            time.sleep(10)

    def run(ep: Episode) -> None:
        with slots[ep.system]:
            s = ep.system
            wait_limit(ep)
            argv = [
                sys.executable,
                str(REPO / "scripts/e2e_run.py"),
                "--platform", args.platform,
                "--suite", args.suite,
                "--entry", ep.entry,
                "--seed", str(ep.seed),
                "--harness", s.harness,
                "--model", s.model,
                "--effort", s.effort,
                "--orientation", s.orientation,
                "--timeout", str(args.timeout),
                "--run-id", f"{args.batch}/{s.dirname}",
                "--output", str(outputs[s]),
                *args.e2e_args,
            ]  # fmt: skip
            log = root / "logs" / f"{s.dirname}__{ep.entry}__{ep.seed}.log"
            started = time.monotonic()
            try:
                for attempt in range(args.retries + 1):
                    # A failed earlier attempt left its workspace behind; keep it aside, so the new
                    # attempt starts from an empty workspace.
                    stale = outputs[s] / "agent" / f"{ep.entry}__{ep.seed}"
                    if stale.exists():
                        stamp = time.strftime("%m%d%H%M%S")
                        stale.rename(stale.with_name(f"{stale.name}.failed-{stamp}"))
                    wait_for_memory(args.min_free_gb)
                    wait_turn()
                    gpu = take_gpu()
                    env = None if gpu is None else dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
                    note(
                        {"event": "start", "system": s.tag, "entry": ep.entry, "seed": ep.seed,
                         "gpu": gpu, "attempt": attempt}
                    )  # fmt: skip
                    try:
                        with log.open("w") as stream:
                            code = subprocess.call(
                                argv, stdout=stream, stderr=subprocess.STDOUT, cwd=REPO, env=env
                            )
                    finally:
                        free_gpu(gpu)
                    if code != 3:  # 3: the provider refused the model (scripts/e2e_run.py)
                        break
                    note(
                        {"event": "provider_refused", "system": s.tag, "entry": ep.entry,
                         "seed": ep.seed, "attempt": attempt, "wait_s": args.retry_wait}
                    )  # fmt: skip
                    print(f"{s.tag} {ep.entry}: provider refused, retry in {args.retry_wait:.0f} s",
                          flush=True)  # fmt: skip
                    if attempt < args.retries:
                        time.sleep(args.retry_wait)
            finally:
                with lock:
                    active.discard((s.tag, ep.entry, ep.seed))
            summary = None
            lines = [ln for ln in log.read_text(errors="replace").splitlines() if ln.strip()]
            if lines and lines[-1].startswith("{"):
                try:
                    summary = json.loads(lines[-1])
                except ValueError:
                    pass
            ok = (ep.entry, ep.seed) in done_pairs(outputs[s])
            archived = None
            if ok and args.archive:
                try:
                    archived = archive_episode(outputs[s], archives[s], ep.entry, ep.seed)
                except OSError as err:
                    archived = f"failed: {err}"
            with lock:
                counts["ok" if ok else "failed"] += 1
                n = counts["ok"] + counts["failed"]
            note(
                {
                    "event": "end",
                    "system": s.tag,
                    "entry": ep.entry,
                    "seed": ep.seed,
                    "exit": code,
                    "result_written": ok,
                    "archived": archived,
                    "success": (summary or {}).get("success"),
                    "usd": (summary or {}).get("usd"),
                    "minutes": round((time.monotonic() - started) / 60, 1),
                }
            )
            print(
                f"[{n}/{len(todo)}] {s.tag} {ep.entry} seed {ep.seed}: "
                f"{'success' if (summary or {}).get('success') else 'no success'}"
                f"{'' if ok else ' (NO RESULT, see ' + str(log) + ')'}",
                flush=True,
            )

    if args.per_system and len(systems) > 1:
        # One worker pool per system: with a single pool, workers that picked up episodes of a
        # system at its cap block there while the other systems' episodes wait behind them
        # (a slow system ended up holding most workers). Total workers stay within --jobs.
        share = {s: min(args.per_system, max(1, args.jobs // len(systems))) for s in systems}
        pools = {s: ThreadPoolExecutor(share[s]) for s in systems}
        try:
            futures = [pools[ep.system].submit(run, ep) for ep in todo]
            for future in futures:
                future.result()
        finally:
            for pool in pools.values():
                pool.shutdown()
    else:
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(run, todo))
    print(json.dumps(dict(counts)), flush=True)
    return 0 if not counts["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
