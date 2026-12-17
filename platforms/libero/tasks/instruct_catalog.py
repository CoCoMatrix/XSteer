"""Reviewed LIBERO scene IDs, English conditions and physical layout parameters."""

import json
from pathlib import Path

HERE = Path(__file__).parent


def catalog(filename):
    return {r["id"]: r for r in json.loads((HERE.parent / "examples" / filename).read_text())}


ACTIVE = catalog("evaluation_tasks.json")
CANDIDATES = ACTIVE
LAYOUTS = json.loads((HERE / "instruct_layouts.json").read_text())


def predicate_name(tokens):
    return "_".join(tokens).lower()
