"""Build an Imitate track from the frozen Instruct track (docs/specs/imitate.md).

Imitate reuses the Instruct scenes, success checks, seeds and instruction; the entry additionally
gets a demonstration, so the prompt is exactly the Instruct track's prompt. Splits map
Spatial/Rebind -> imitate_target, Motion -> imitate_manner, Composition -> imitate_sequence,
Novel -> imitate_novel; other splits are left out.
An entry is kept only if a demo exists for it: a record in --records, or its id in --videos (a
text file with one entry id per line, e.g. a listing of the demo directory); with
--require-video, also its video under a local --uri-root. --splits keeps only the named Imitate
splits. --generic-prompt replaces the instruction with the generic prompt (an ablation).

Demo records: <records>/<entry_id>.json with the recording seed under "seed" (as written by the
Imitate demo recorders). The video is <uri_root>/<entry_id>.mp4; uri_root may be an hf:// URI
(xsteer/assets.py), which is how the released suites point at the videos on Hugging Face.

It reads the instruct track of suites/<platform>/v1.0.json and freezes the result as its imitate
(robot demos) or imitate_human (human-hand demos) track.

usage: python scripts/build_imitate_suite.py --platform libero --track imitate \\
           --videos ids.txt --source self \\
           --uri-root hf://datasets/COCOMatrix/XSteer/imitate/eval/libero_plus/robot
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from xsteer.schema.suite import (
    RELEASE,
    DemoRef,
    DemoSource,
    Split,
    Suite,
    SuiteEntry,
    Track,
    add_track,
    load_suite,
)

PROMPT = "Follow the demonstration."
SPLITS = {
    Split.SPATIAL: Split.IMITATE_TARGET,
    Split.REBIND: Split.IMITATE_TARGET,
    Split.MOTION: Split.IMITATE_MANNER,
    Split.COMPOSITION: Split.IMITATE_SEQUENCE,
    Split.NOVEL: Split.IMITATE_NOVEL,
}


def imitate_entry(entry: SuiteEntry, demo: DemoRef, generic_prompt: bool = False) -> SuiteEntry:
    """The Instruct entry with a demo; the instruction stays the Instruct prompt unless
    ``generic_prompt`` asks for the ``Follow the demonstration.`` ablation."""
    data = entry.model_dump(mode="json")
    data.update(
        track=Track.IMITATE.value,
        split=SPLITS[entry.split].value,
        instruction=PROMPT if generic_prompt else entry.instruction,
        demo=demo.model_dump(mode="json"),
    )
    if generic_prompt:
        note = f"Instruct instruction: {entry.instruction}"
        data["notes"] = f"{note}. {entry.notes}".strip() if entry.notes else note
    return SuiteEntry.model_validate(data)


def build(
    instruct: Suite,
    records: Path | None,
    uri_root: str,
    source: DemoSource,
    version: str,
    splits: set[Split] | None = None,
    require_video: bool = False,
    generic_prompt: bool = False,
    videos: set[str] | None = None,
    seeds: dict[str, int] | None = None,
) -> Suite:
    """seeds: entry id -> recording seed, used when there is no record for the entry."""
    entries = []
    for entry in instruct.entries:
        record = records / f"{entry.entry_id}.json" if records is not None else None
        has_record = record is not None and record.exists()
        if entry.split not in SPLITS:
            continue
        if not has_record and (videos is None or entry.entry_id not in videos):
            continue
        if splits is not None and SPLITS[entry.split] not in splits:
            continue
        if require_video and not Path(uri_root, f"{entry.entry_id}.mp4").exists():
            continue
        if has_record:
            seed = json.loads(record.read_text()).get("seed")
        else:
            seed = (seeds or {}).get(entry.entry_id)
        uri = f"{uri_root.rstrip('/')}/{entry.entry_id}.mp4"
        demo = DemoRef(uri=uri, source=source, source_seed=seed)
        entries.append(imitate_entry(entry, demo, generic_prompt))
    groups: dict[str, int] = {}
    for e in entries:
        if e.counterfactual_group:
            groups[e.counterfactual_group] = groups.get(e.counterfactual_group, 0) + 1
    for e in entries:  # a group needs two members; drop the link when a partner has no demo
        if e.counterfactual_group and groups[e.counterfactual_group] < 2:
            e.counterfactual_group = None
    return Suite(suite_version=version, platform=instruct.platform, entries=entries)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--platform", required=True)
    ap.add_argument("--records", type=Path, help="demo record directory (<entry_id>.json)")
    ap.add_argument("--videos", type=Path, help="text file of entry ids that have a demo video")
    ap.add_argument("--uri-root", required=True)
    ap.add_argument("--source", default="self", choices=[s.value for s in DemoSource])
    ap.add_argument("--track", required=True, choices=("imitate", "imitate_human"))
    ap.add_argument("--splits", nargs="+", choices=[s.value for s in set(SPLITS.values())])
    ap.add_argument("--require-video", action="store_true")
    ap.add_argument("--generic-prompt", action="store_true")
    args = ap.parse_args()
    if args.records is None and args.videos is None:
        ap.error("give --records and/or --videos")
    root = Path(__file__).resolve().parents[1] / "suites" / args.platform
    release = root / f"{RELEASE}.json"
    instruct = load_suite(release, "instruct")
    splits = {Split(s) for s in args.splits} if args.splits else None
    suite = build(
        instruct,
        args.records,
        args.uri_root,
        DemoSource(args.source),
        f"{RELEASE}-{args.track}",
        splits,
        args.require_video,
        args.generic_prompt,
        set(args.videos.read_text().split()) if args.videos else None,
    )
    add_track(release, args.track, suite)
    evaluated = [e for e in suite.entries if e.evaluated]
    episodes = sum(len(e.eval_seeds) for e in evaluated)
    print(
        f"{release} {args.track}: {len(suite.entries)} entries, "
        f"{len(evaluated)} evaluated, {episodes} episodes"
    )


if __name__ == "__main__":
    main()
