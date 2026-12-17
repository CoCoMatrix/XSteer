"""Explicit in-memory path translation; source indexes are never rewritten."""

from __future__ import annotations

import copy
from pathlib import Path


def mappings(values):
    pairs = []
    for item in values:
        old, sep, new = item.partition("=")
        if (
            not sep
            or not old
            or not new
            or not Path(old).is_absolute()
            or not Path(new).is_absolute()
        ):
            raise ValueError("Path mappings must be absolute OLD_PREFIX=NEW_PREFIX pairs")
        pairs.append((Path(old), Path(new)))
    return sorted(pairs, key=lambda pair: len(pair[0].parts), reverse=True)


def translate(value, pairs):
    path = Path(value)
    for old, new in pairs:
        try:
            return str(new / path.relative_to(old))
        except ValueError:
            continue
    return str(path)


def remap_index(index, values):
    pairs = mappings(values)
    if not pairs:
        return index
    result = copy.deepcopy(index)
    for episode in result["episodes"]:
        episode["file"] = translate(episode["file"], pairs)
        if "videos" in episode:
            episode["videos"] = {k: translate(v, pairs) for k, v in episode["videos"].items()}
    for stage in result.get("stages", {}).values():
        for key in ("overlay", "source_overlay"):
            if stage.get(key):
                stage[key] = translate(stage[key], pairs)
    return result
