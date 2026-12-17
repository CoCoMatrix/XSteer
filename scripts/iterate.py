"""Run the frozen Iterate roster through the Bench robot server and the Codex CLI.

    python scripts/iterate.py --list
    python scripts/iterate.py --instance RT-E-G__100 --inputs iterate-inputs --check-reset
    python scripts/iterate.py --instance RT-E-G__100 --inputs iterate-inputs --mode paired
    python scripts/iterate.py --platform robocasa365 --inputs iterate-inputs --mode paired

Run from the repository root, with --python the interpreter of the platform's simulator
environment. Spec: docs/specs/iterate.md.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xsteer.tracks.iterate import (  # noqa: E402
    MODES,
    accepted,
    environment,
    instances,
    load,
    manifest,
)


def arguments(row, mode, output, pinned, case=None):
    args = [
        "--platform", row["platform"],
        "--suite", row["suite"],
        "--entry", row["task"],
        "--seed", str(row["seed"]),
        "--motion-scale", str(row["scale"]),
        "--max-commands", str(row["max_commands"]),
        "--max-tool-calls", str(row["max_tools"]),
        "--max-information-calls", str(row["max_information"]),
        "--orientation", row["orientation"],
        "--harness", "codex",
        "--model", pinned["model"],
        "--effort", pinned["effort"],
        "--auth", "chatgpt",
        "--iterate-harness", pinned["harness"],
        "--timeout", str(pinned["wall_timeout"]),
        "--run-id", row["key"] + "-" + mode,
        "--output", str(output),
    ]  # fmt: skip
    if mode == "A":
        return args + ["--natural-full-memory"]
    args += ["--recovery-case", str(case), "--memory-mode", mode]
    if mode == "short":
        short = pinned["short"]
        args += ["--memory-k", str(short["memory_k"])]
        args += ["--refresh-interval", str(short["refresh_interval"])]
    return args


def run(row, mode, opts, pinned):
    directory = opts.output / row["key"] / mode
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "episode.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output = directory / "episode"
        if output.exists():
            accepted(output, row, mode, pinned)
            return
        case = None
        if mode != "A":
            source = opts.output / row["key"] / "A" / "episode"
            if source.is_dir():
                success = accepted(source, row, "A", pinned)
            else:
                source = opts.inputs / row["key"] / "A"
                outcome = load(source / "commands" / (row["key"] + ".outcome.json"))
                success = outcome["final_success"]
                if success is not row["a_success"]:
                    raise ValueError(f"Archived A outcome disagrees for {row['key']}")
            data = load(opts.inputs / row["key"] / "case.json")
            if (data["task"], data["seed"], data["layout_seed"]) != (
                row["task"],
                int(row["seed"]),
                int(row["layout_seed"]),
            ):
                raise ValueError(f"Incorrect frozen case for {row['key']}")
            data.update(source=str(source), episode1_final_success=success)
            if "camera_snapshot" in data:
                cameras = opts.inputs / row["key"] / "cameras"
                if not cameras.is_dir():
                    raise FileNotFoundError(cameras)
                data["camera_snapshot"] = str(cameras)
            case = directory / "case.json"
            case.write_text(json.dumps(data))
        env = dict(
            os.environ,
            PYTHONPATH=str(ROOT),
            XSTEER_OUTPUT=str(opts.output),
            **environment(row, opts.inputs),
        )
        subprocess.run(
            [
                opts.python,
                str(ROOT / "scripts/e2e_run.py"),
                *arguments(row, mode, output, pinned, case),
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        accepted(output, row, mode, pinned)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--instance")
    parser.add_argument("--platform", choices=("robotwin", "robocasa365"))
    parser.add_argument("--mode", choices=("A", "paired", *MODES), default="paired")
    parser.add_argument("--inputs", type=Path, default=Path("iterate-inputs"))
    parser.add_argument("--output", type=Path, default=Path("iterate-runs"))
    parser.add_argument(
        "--python", default=sys.executable, help="Python of this platform's simulator environment"
    )
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--check-reset", action="store_true", help="verify the frozen B start in the real simulator"
    )
    parser.add_argument(
        "--preflight", action="store_true", help="load real adapters and suites without a model"
    )
    opts = parser.parse_args()
    opts.inputs = opts.inputs.resolve()
    opts.output = opts.output.resolve()
    rows = instances(opts.instance, opts.platform)
    if not rows:
        parser.error("no frozen instances match")
    if opts.list:
        for r in rows:
            print(r["key"], r["platform"], r["category"])
        return
    if len({r["platform"] for r in rows}) > 1:
        parser.error("select one platform per simulator environment")
    pinned = manifest()
    if not (opts.preflight or opts.check_reset):
        binary = os.environ.get("XSTEER_CODEX_BIN", "codex")
        version = subprocess.check_output([binary, "--version"], text=True).strip()
        if version != f"codex-cli {pinned['codex']}":
            parser.error(f"this experiment requires official Codex {pinned['codex']}")
    for row in rows:
        env = dict(os.environ, PYTHONPATH=str(ROOT), **environment(row, opts.inputs))
        if opts.check_reset:
            command = ["-m", "xsteer.tracks.iterate", "check-reset", row["key"], str(opts.inputs)]
            subprocess.run([opts.python, *command], cwd=ROOT, env=env, check=True)
            continue
        if opts.preflight:
            command = ["-m", "xsteer.tracks.iterate", "preflight", row["key"], str(opts.inputs)]
            subprocess.run([opts.python, *command], cwd=ROOT, env=env, check=True)
            continue
        for mode in MODES if opts.mode == "paired" else (opts.mode,):
            run(row, mode, opts, pinned)


if __name__ == "__main__":
    main()
