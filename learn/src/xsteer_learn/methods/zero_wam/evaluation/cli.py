"""Plan, run and summarize one benchmark, level and visual source at a time."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from .plan import build, check, LEVELS, sha, verify_plan
from .results import store, summarize
from .worker import adapter, ROOT


def command_line(slug):
    p = argparse.ArgumentParser(description="Zero-WAM evaluation for " + slug)
    commands = p.add_subparsers(dest="command", required=True)
    for name in ("plan", "run", "summary"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--plan", type=Path, required=True, help="Frozen episode plan")
        if name != "summary":
            cmd.add_argument("--suite", type=Path, required=True)
            cmd.add_argument("--demos", type=Path, required=True)
        if name == "plan":
            cmd.add_argument("--level", required=True, choices=LEVELS)
            cmd.add_argument("--source", choices=("human", "robot"), default="human")
            cmd.add_argument("--variants", type=Path, help="Restrict Standard to mapped Target/Manner parents")
            cmd.add_argument("--entries", type=Path, help="Optional JSON array of selected entry IDs")
            cmd.add_argument("--bindings", type=Path, help="Explicit entry-to-video mapping")
        else:
            cmd.add_argument("--output", type=Path, required=True)
        if name == "run":
            cmd.add_argument("--base", type=Path, required=True, help="VAE and text components")
            cmd.add_argument("--transformer", type=Path, required=True, help="Exported transformer directory")
            cmd.add_argument("--stats", type=Path, required=True, help="Matching action statistics")
            cmd.add_argument("--empty", type=Path, required=True, help="Negative prompt tensor")
            cmd.add_argument("--policy-python", default=sys.executable)
            cmd.add_argument("--rank", type=int, default=0)
            cmd.add_argument("--world-size", type=int, default=1)
    p.set_defaults(slug=slug)
    return p.parse_args()


def fingerprint(paths, root):
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0" + sha(path).encode())
    return digest.hexdigest()


def identify(args, spec, plan):
    model = args.transformer
    files = [p for p in model.rglob("*") if p.is_file() and p.suffix in (".json", ".safetensors", ".bin")]
    check((model / "config.json").is_file() and any(p.suffix in (".safetensors", ".bin") for p in files),
          "Expected exported transformer with config and weights")
    base_files = []
    for name in ("vae", "text_encoder", "tokenizer"):
        folder = args.base / name
        items = [p for p in folder.rglob("*") if p.is_file() and not p.name.startswith(".")]
        check(items, "Missing component: " + name)
        base_files.extend(items)
    spec.statistics(json.loads(args.stats.read_bytes()))
    code = list((ROOT / "evaluation").glob("*.py"))
    code += list((ROOT / "benchmarks" / args.slug / "eval").glob("*.py"))
    code += list((ROOT / "core/repo/wan_va").rglob("*.py"))
    if spec.PLATFORM == "robocasa_gr1":
        code.append(ROOT / "benchmarks/robocasa_gr1/code/action_contract.py")
    return dict(platform=spec.PLATFORM, level=plan["level"], source=plan["source"],
                plan_sha256=sha(args.plan), suite_sha256=plan["suite_sha256"],
                transformer_sha256=fingerprint(files, model), base_sha256=fingerprint(base_files, args.base),
                code_sha256=fingerprint(code, ROOT), stats_sha256=sha(args.stats), empty_sha256=sha(args.empty),
                attn_window=spec.WINDOW, frame_chunk_size=spec.CHUNK, action_per_frame=spec.ACTIONS_PER_FRAME,
                cameras=list(spec.CAMERAS.values()))


def main(slug):
    args = command_line(slug)
    spec = adapter(slug)
    check(not args.plan.resolve().is_relative_to(ROOT), "Keep plans outside the source tree")
    if args.command == "plan":
        plan = build(spec.PLATFORM, args)
        verify_plan(plan, spec.PLATFORM, args.suite)
        store(args.plan, plan)
        print(json.dumps(dict(entries=plan["entries"], episodes=len(plan["episodes"]),
                              plan_sha256=sha(args.plan))))
        return
    check(not args.output.resolve().is_relative_to(ROOT), "Keep results outside the source tree")
    plan = json.loads(args.plan.read_bytes())
    entries = verify_plan(plan, spec.PLATFORM, getattr(args, "suite", None))
    if args.command == "summary":
        print(json.dumps(summarize(args.output, plan, sha(args.plan)), indent=2))
        return
    from .rollout import run
    assets = {k: str(getattr(args, k).resolve()) for k in ("base", "transformer", "stats", "empty")}
    run(args, plan, entries, spec, identify(args, spec, plan), assets)
