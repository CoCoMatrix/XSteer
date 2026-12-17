"""Imitate track: the task arrives as a demonstration (self / cross / human), maybe with text.

Spec: docs/specs/imitate.md. Not implemented yet (README: C2).
"""

from __future__ import annotations

from xsteer.platform import PlatformAdapter
from xsteer.schema.result import EpisodeResult
from xsteer.schema.suite import SuiteEntry


def run_episode(adapter: PlatformAdapter, entry: SuiteEntry, seed: int, system) -> EpisodeResult:
    raise NotImplementedError("imitate runner not implemented yet")
