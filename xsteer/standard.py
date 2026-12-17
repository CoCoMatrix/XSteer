"""Standard reference suites: the official mother task of each evaluated variant, run unmodified.

The ``standard`` track of ``suites/<platform>/v1.0.json`` (version ``v1.0-standard``) holds
one entry per mother task (``base_task``) of the variants the ``instruct`` track evaluates, so
that each variant's success rate can be compared with its mother task's at the task level
(``xsteer/report.py --standard``). Seeds are not matched episode by episode.

- Composition and Novel variants have no single mother task to compare with and are left out.
- ``platforms/<platform>/protocol.py:standard_spec(task)`` gives the eval seeds and step limit
  of a mother task, or None to leave it out. A platform without ``standard_spec`` has no
  standard suite yet.
- The entries are the platform's own tasks: native instruction, native success, no predicate.
- The base suite is read from its committed file, so the standard suite follows exactly what
  that version evaluates; it is frozen like any other version and never overwritten.
"""

from __future__ import annotations

import importlib

from xsteer.schema.suite import Acceptance, PlanStep, Split, Suite, SuiteEntry, Track

SUFFIX = "-standard"
NOT_COMPARED = frozenset({Split.COMPOSITION, Split.NOVEL})


def standard_id(platform: str, task: str) -> str:
    return f"{platform}-standard-{task}"


def compared_variants(suite: Suite) -> list[SuiteEntry]:
    """Evaluated variants that are compared with a mother task."""
    return [e for e in suite.entries if e.evaluated and e.split not in NOT_COMPARED]


def build_standard_suite(platform: str, version: str) -> Suite:
    if not version.endswith(SUFFIX):
        raise ValueError(f"a standard suite version ends with {SUFFIX!r}")
    from xsteer.evaluate import load_suite

    base = load_suite(platform, version[: -len(SUFFIX)])
    protocol = importlib.import_module(f"platforms.{platform}.protocol")
    if not hasattr(protocol, "standard_spec"):
        raise ValueError(f"platforms/{platform}/protocol.py defines no standard_spec")
    variants: dict[str, list[str]] = {}
    for entry in compared_variants(base):
        variants.setdefault(entry.base_task, []).append(entry.entry_id)
    entries = []
    for task, ids in variants.items():
        spec = protocol.standard_spec(task)
        if spec is None:
            continue
        seeds = list(spec["eval_seeds"])
        entries.append(
            SuiteEntry(
                entry_id=standard_id(platform, task),
                platform=platform,
                track=Track.INSTRUCT,
                split=Split.STANDARD,
                base_task=task,
                task=task,
                task_kwargs=dict(spec.get("task_kwargs", {})),
                seeds=seeds,
                reference_plan=[PlanStep(subtask="native task", predicate="native_success")],
                acceptance=Acceptance.ACCEPTED,
                notes="official task; mother task of " + ", ".join(ids),
                eval_seeds=seeds,
                max_steps=spec.get("max_steps"),
            )
        )
    if not entries:
        raise ValueError(f"{platform} {version}: no mother task to evaluate")
    return Suite(suite_version=version, platform=platform, entries=entries)
