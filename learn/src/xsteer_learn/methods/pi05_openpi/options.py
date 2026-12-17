"""Strict experiment-file and command-line resolution without importing model stacks."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import yaml

from .configuration import CONDITIONS, DEFAULT_SAVE_EVERY, PLATFORMS, recipe

CONFIG_KEYS = {
    "platform",
    "condition",
    "steps",
    "batch",
    "devices",
    "save_every",
    "seed",
    "read_workers",
    "prefetch",
    "rtc_max_delay",
}
DEFAULTS = dict(
    steps=30000,
    batch=64,
    devices=8,
    save_every=DEFAULT_SAVE_EVERY,
    seed=42,
    read_workers=8,
    prefetch=2,
    rtc_max_delay=0,
)


def arguments(argv=None):
    p = argparse.ArgumentParser(
        description="Train state-conditioned OpenPI pi0.5 on stage annotations"
    )
    p.add_argument("platform", nargs="?", choices=PLATFORMS)
    p.add_argument("--config", type=Path)
    p.add_argument("--condition", choices=CONDITIONS)
    p.add_argument("--run")
    for name in DEFAULTS:
        p.add_argument("--" + name.replace("_", "-"), type=int)
    p.add_argument("--prepared-root", type=Path)
    p.add_argument("--checkpoint-root", type=Path)
    p.add_argument("--cache-root", type=Path)
    p.add_argument("--base-params", type=Path)
    p.add_argument("--openpi-root", type=Path, default=os.environ.get("PI05_OPENPI_ROOT"))
    p.add_argument("--path-map", action="append", default=[])
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--shape-check", action="store_true")
    p.add_argument(
        "--inspect", action="store_true", help="Print resolved settings without loading data or JAX"
    )
    a = p.parse_args(argv)
    conf = {}
    if a.config:
        conf = yaml.safe_load(a.config.read_text())
        if not isinstance(conf, dict) or set(conf) - CONFIG_KEYS:
            p.error("Config must be a mapping with only: " + ", ".join(sorted(CONFIG_KEYS)))
    for name in ["platform", "condition", *DEFAULTS]:
        value = getattr(a, name)
        if value is None:
            value = conf.get(name, DEFAULTS.get(name))
            setattr(a, name, value)
    if a.platform not in PLATFORMS or a.condition not in CONDITIONS:
        p.error("Specify platform and condition, either as arguments or in --config")
    if any(type(getattr(a, n)) is not int for n in DEFAULTS):
        p.error("Numeric settings must be integers")
    if (
        min(a.steps, a.batch, a.devices, a.read_workers, a.save_every) < 1
        or a.batch % a.devices
        or not 0 <= a.prefetch <= 4
        or a.seed < 0
        or a.rtc_max_delay < 0
    ):
        p.error("Invalid steps/batch/devices/read-workers/save-every/prefetch/seed")
    if a.check and a.shape_check:
        p.error("--check and --shape-check are mutually exclusive")
    if a.run is None:
        if not (a.check or a.shape_check or a.inspect):
            p.error("--run is required for training")
        a.run = "preflight"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}", a.run):
        p.error("Invalid run name")
    return a


def resolved_spec(a):
    spec = recipe(a.platform, a.condition)
    spec.update(
        seed=a.seed,
        save_every=a.save_every,
        global_batch=a.batch,
        fsdp_devices=a.devices,
        steps=a.steps,
        path_map=a.path_map,
        rtc_max_delay=a.rtc_max_delay,
    )
    if a.prepared_root:
        spec["data_root"] = str(a.prepared_root.expanduser().resolve() / a.platform)
    for name in ["checkpoint_root", "cache_root", "base_params"]:
        if getattr(a, name):
            spec[name] = str(getattr(a, name).expanduser().resolve())
    if a.openpi_root:
        spec["openpi_root"] = str(a.openpi_root.expanduser().resolve())
    return spec


def inspect_settings(a, spec):
    return json.dumps(
        dict(
            recipe=spec,
            run=a.run,
            read_workers=a.read_workers,
            prefetch=a.prefetch,
            resume=a.resume,
        ),
        indent=2,
    )
