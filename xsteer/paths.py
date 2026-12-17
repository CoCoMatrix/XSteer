"""Shared-storage layout. Data and outputs never go into git.

$XSTEER_DATA/<platform>/raw/          original training data (read-only)
$XSTEER_DATA/<platform>/annotations/  EpisodeAnnotation JSON + geometry npz
$XSTEER_DATA/<platform>/demos/        test-time demos for the Imitate track
$XSTEER_OUTPUT/runs/<run_id>/         results.jsonl, command logs, config snapshot
$XSTEER_OUTPUT/check_task/<platform>/ summary.json and review.jpg
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

DataKind = Literal["raw", "annotations", "demos"]


def _root(var: str) -> Path:
    value = os.environ.get(var)
    if not value:
        raise RuntimeError(f"environment variable {var} is not set (see README: Quick start)")
    return Path(value)


def data_dir(platform: str, kind: DataKind) -> Path:
    if kind not in ("raw", "annotations", "demos"):
        raise ValueError(f"unknown data kind: {kind}")
    return _root("XSTEER_DATA") / platform / kind


def run_dir(run_id: str) -> Path:
    return _root("XSTEER_OUTPUT") / "runs" / run_id


def check_task_dir(platform: str) -> Path:
    return _root("XSTEER_OUTPUT") / "check_task" / platform
