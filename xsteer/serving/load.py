"""Build a model from policies/<name>/ or learn/policies/<name>/ (model.py defines Model,
deploy.yml its config)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
# Benchmark-side policies first, then the baselines in learn/.
POLICY_DIRS = (ROOT / "policies", ROOT / "learn" / "policies")


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    """key=value pairs; values are parsed as YAML scalars (numbers, booleans, null)."""
    import yaml

    overrides = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not key:
            raise ValueError(f"expected key=value, got {pair!r}")
        overrides[key] = yaml.safe_load(value)
    return overrides


def load_model(policy: str | Path, overrides: dict[str, Any] | None = None) -> Any:
    """`policy` is a name under policies/ or learn/policies/, or a path to a policy directory."""
    import yaml

    if Path(policy).is_dir():
        directory = Path(policy)
    else:
        found = [d / str(policy) for d in POLICY_DIRS if (d / str(policy)).is_dir()]
        directory = found[0] if found else POLICY_DIRS[0] / str(policy)
    model_file = directory / "model.py"
    if not model_file.is_file():
        raise FileNotFoundError(f"{model_file} not found")
    config_file = directory / "deploy.yml"
    config = (yaml.safe_load(config_file.read_text()) or {}) if config_file.is_file() else {}
    config.update(overrides or {})
    config.setdefault("policy_dir", str(directory))
    spec = importlib.util.spec_from_file_location(f"xsteer_policy_{directory.name}", model_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model(config)
    model.policy_name = directory.name  # reported by describe(), recorded with every result
    return model
