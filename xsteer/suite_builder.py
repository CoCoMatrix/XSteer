"""Collect suite entries from platforms/<name>/variants/ (the variant contract).

- Every module ``platforms/<name>/variants/<track>/<split>.py`` (names starting with "_" are
  skipped) defines ``build() -> list[SuiteEntry]``.
- Every explicit ``success_predicate`` and every reference-plan step predicate is registered in
  ``platforms/<name>/predicates.py:PREDICATES``.
- A frozen version (anything but ``dev``) keeps accepted entries only, and applies the
  platform's evaluation protocol ``platforms/<name>/protocol.py`` when there is one: it sets
  ``eval_seeds`` (and ``max_steps``) on the entries that are evaluated.

See platforms/_template/ for a worked example.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
from collections.abc import Sequence

from xsteer.schema.suite import Acceptance, Suite, SuiteEntry, Track


def collect_entries(platform: str) -> list[SuiteEntry]:
    entries: list[SuiteEntry] = []
    for track in Track:
        pkg_name = f"platforms.{platform}.variants.{track.value}"
        try:
            pkg = importlib.import_module(pkg_name)
        except ModuleNotFoundError as err:
            if err.name == pkg_name:  # this track has not started on this platform
                continue
            raise
        for info in pkgutil.iter_modules(pkg.__path__):
            if info.name.startswith("_"):
                continue
            module = importlib.import_module(f"{pkg_name}.{info.name}")
            entries.extend(module.build())
    return entries


def primary_entry_ids(entries: Sequence[SuiteEntry]) -> set[str]:
    """Entries a protocol evaluates by default: every entry outside a counterfactual group and
    the first member (in suite order) of each group, i.e. its OOD condition "A"."""
    seen: set[str] = set()
    primary: set[str] = set()
    for entry in entries:
        group = entry.counterfactual_group
        if group is None:
            primary.add(entry.entry_id)
        elif group not in seen:
            seen.add(group)
            primary.add(entry.entry_id)
    return primary


def _load_protocol(platform: str):
    name = f"platforms.{platform}.protocol"
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as err:
        if err.name == name:
            return None
        raise


def apply_protocol(platform: str, entries: list[SuiteEntry]) -> list[SuiteEntry]:
    """Set the formal-evaluation fields from platforms/<platform>/protocol.py.

    The protocol module defines ``TRIALS`` (eval seeds per evaluated entry) and
    ``eval_spec(entry, entries) -> dict | None`` returning ``eval_seeds`` and optionally
    ``max_steps`` for an evaluated entry, None otherwise. It may define
    ``check(entries)`` for platform-specific checks on the result.
    """
    protocol = _load_protocol(platform)
    if protocol is None:
        return entries
    out = []
    for entry in entries:
        spec = protocol.eval_spec(entry, entries)
        if spec is None:
            out.append(entry)
            continue
        data = entry.model_dump()
        data.update(spec)
        updated = SuiteEntry.model_validate(data)
        if len(updated.eval_seeds) != protocol.TRIALS:
            raise ValueError(
                f"{entry.entry_id}: {len(updated.eval_seeds)} eval seeds, "
                f"the {platform} protocol needs {protocol.TRIALS}"
            )
        out.append(updated)
    if not any(entry.evaluated for entry in out):
        raise ValueError(f"the {platform} protocol evaluates no entry")
    if hasattr(protocol, "check"):
        protocol.check(out)
    return out


def _registered(predicates, name: str) -> bool:
    """A predicate is registered if PREDICATES resolves it (a dict, or a dict with __missing__)."""
    try:
        predicates[name]
    except KeyError:
        return False
    return True


def build_suite(platform: str, version: str) -> Suite:
    entries = collect_entries(platform)
    required = {e.success_predicate for e in entries if e.success_predicate is not None}
    required.update(step.predicate for entry in entries for step in entry.reference_plan)
    if required:
        predicates = importlib.import_module(f"platforms.{platform}.predicates").PREDICATES
        missing = sorted(name for name in required if not _registered(predicates, name))
        if missing:
            raise ValueError(f"predicates not registered in {platform}/predicates.py: {missing}")
    if version != "dev":
        candidates = [e for e in entries if e.acceptance is not Acceptance.ACCEPTED]
        grouped = sorted(e.entry_id for e in candidates if e.counterfactual_group is not None)
        if grouped:
            raise ValueError(
                "a frozen suite takes accepted entries only, and these unaccepted entries "
                f"belong to counterfactual groups: {grouped}"
            )
        if candidates:
            ids = ", ".join(e.entry_id for e in candidates)
            print(f"{platform} {version}: leaving out unaccepted entries: {ids}", file=sys.stderr)
        accepted = {e.entry_id for e in entries} - {e.entry_id for e in candidates}
        entries = [e for e in entries if e.entry_id in accepted]
        if not entries:
            raise ValueError(f"{platform} has no accepted entries for a frozen suite")
        entries = apply_protocol(platform, entries)
    return Suite(suite_version=version, platform=platform, entries=entries)
