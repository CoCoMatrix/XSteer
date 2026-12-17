"""Pinned upstream JAX trainer, with a CPFS stage-annotation data provider."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import types
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .conditioning import Preprocessor
from .configuration import ROOT, train_config
from .dataset import Dataset, EpochSampler
from .options import arguments, inspect_settings, resolved_spec


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(spec, workers=8):
    from openpi.shared import normalize

    vendor = Path(spec.get("openpi_root", ""))
    if not spec.get("openpi_root"):
        raise ValueError("Set --openpi-root or PI05_OPENPI_ROOT to the pinned OpenPI checkout")
    if (
        subprocess.check_output(["git", "-C", str(vendor), "rev-parse", "HEAD"], text=True).strip()
        != spec["openpi_commit"]
    ):
        raise ValueError("Wrong upstream OpenPI revision")
    subprocess.run(["git", "-C", str(vendor), "diff", "--quiet", "HEAD", "--"], check=True)
    root = Path(spec["data_root"])
    ready = json.loads((root / "READY.json").read_text())
    for name, key in (("dataset.json", "dataset_sha256"), ("norm_stats.json", "norm_sha256")):
        if digest(root / name) != ready[key]:
            raise ValueError(f"Prepared input modified: {name}")
    if ready["schema"] != spec["schema"] or ready["platform"] != spec["platform"]:
        raise ValueError("Wrong prepared dataset")
    dataset = Dataset(root, spec, workers)
    stats = normalize.load(root)
    for key, dim in (("state", spec["state_dim"]), ("actions", spec["native_action_dim"])):
        value = stats[key]
        for field in ("mean", "std", "q01", "q99"):
            v = getattr(value, field)
            if v.shape != (dim,) or not np.isfinite(v).all():
                raise ValueError("Invalid normalization")
        if np.any(value.q99 < value.q01) or np.any(value.std < 0):
            raise ValueError("Invalid normalization range")
    if (
        not spec["base_params"]
        or not (Path(spec["base_params"]) / "_CHECKPOINT_METADATA").is_file()
    ):
        raise FileNotFoundError("pi05_base weights missing")
    pre = Preprocessor(spec, stats)
    ids = np.unique([0, len(dataset) // 2, len(dataset) - 1])
    batch = dataset.fetch(ids)
    obs, actions = pre.training_pair(batch)
    # Exercise the prefix itself: Observation.state alone is insufficient for pi05.
    norm = pre.state_normalize({"state": batch["state"]})["state"][0]
    lo, hi = (
        pre.tokens(str(batch["prompt"][0]), np.full_like(norm, -0.75))[0],
        pre.tokens(str(batch["prompt"][0]), np.full_like(norm, 0.75))[0],
    )
    if np.array_equal(lo, hi):
        raise AssertionError("State did not alter language prefix")
    # Scan every unique prompt with worst-case, three-digit discrete state tokens.
    prompts = (
        {item["task_instruction"] for item in dataset.conditions.values()}
        if spec["condition"] in ("task_canvas", "task")
        else {row[2] for row in dataset.rows}
    )
    for prompt in prompts:
        pre.tokens(prompt, np.full(spec["state_dim"], 0.75))
    if actions.shape != (len(ids), spec["action_horizon"], 32):
        raise AssertionError("Invalid model action shape")
    print(
        f"PREFLIGHT PASS {spec['platform']} {spec['condition']}: "
        f"{len(dataset):,} frames, {len(dataset.episodes):,} episodes, "
        f"state={spec['state_dim']}, actions={spec['native_action_dim']}, "
        f"horizon={spec['action_horizon']}, prompts={len(prompts)}",
        flush=True,
    )
    return dataset, stats, pre, ready


def main():
    a = arguments()
    spec = resolved_spec(a)
    if a.inspect:
        print(inspect_settings(a, spec))
        return
    dataset, stats, pre, ready = validate(spec, a.read_workers)
    cfg = train_config(spec, a.run, a.devices, a.batch, a.steps, a.resume, save_every=a.save_every)
    declared = cfg.data.create(cfg.assets_dirs, cfg.model)
    if declared.asset_id != a.platform or not declared.use_quantile_norm:
        raise ValueError("Declared data assets disagree with the reader")
    if a.check:
        dataset.close()
        print(
            f"CONFIG PASS state_input={cfg.model.discrete_state_input} full_finetune=True "
            f"batch={cfg.batch_size} fsdp={cfg.fsdp_devices} "
            f"steps={cfg.num_train_steps} save_every={cfg.save_interval}",
            flush=True,
        )
        return
    import jax

    if (
        jax.process_count() != 1
        or jax.device_count() != a.devices
        or jax.local_device_count() != a.devices
    ):
        raise RuntimeError(
            f"Expected one process / {a.devices} local accelerators; got {jax.devices()}"
        )
    if not a.shape_check and jax.default_backend() == "cpu":
        raise RuntimeError("Training requires accelerators")
    # Inject only the provider; the version-pinned upstream training loop remains unmodified.
    provider = types.ModuleType("openpi.training.data_loader")
    sys.modules[provider.__name__] = provider
    provider.DataLoader = object  # runtime annotation in upstream checkpoints
    from openpi.training import config

    module_spec = importlib.util.spec_from_file_location(
        "upstream_train", Path(spec["openpi_root"]) / "scripts/train.py"
    )
    upstream = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(upstream)
    from openpi.models import model

    from .orbax_compat import restore_params_compat

    model.restore_params = restore_params_compat
    if a.shape_check:
        from openpi.training import sharding

        mesh = sharding.make_mesh(a.devices)
        state, state_sharding = upstream.init_train_state(
            cfg, jax.random.key(a.seed), mesh, resume=True
        )
        pair = jax.tree.map(
            lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), pre.training_pair(dataset.fetch([0]))
        )
        jax.eval_shape(
            lambda s, b: upstream.train_step(cfg, jax.random.key(a.seed + 1), s, b), state, pair
        )
        size = sum(
            x.size * np.dtype(x.dtype).itemsize
            for x in jax.tree.leaves(state)
            if hasattr(x, "dtype")
        )
        dataset.close()
        print(
            "SHAPE CHECK PASS: full parameter/optimizer/EMA state and training gradient graph; "
            f"checkpoint_state_bytes={size}; no optimizer step executed",
            flush=True,
        )
        return
    checkpoint_root = Path(spec["checkpoint_root"])
    prepared_root = Path(spec["data_root"]).resolve()
    if checkpoint_root.resolve().is_relative_to(prepared_root):
        raise ValueError("Checkpoint output must be outside prepared inputs")
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(checkpoint_root).free < 140 * 1024**3:
        raise OSError(
            "Less than 140 GiB free for checkpoint rotation. "
            "Set --checkpoint-root or PI05_CHECKPOINT_ROOT to a larger mounted directory."
        )
    save = upstream._checkpoints.save_state

    def checked_save(manager, state, loader, step):
        required = (
            sum(
                x.size * np.dtype(x.dtype).itemsize
                for x in jax.tree.leaves(state)
                if hasattr(x, "dtype")
            )
            + 10 * 1024**3
        )
        if shutil.disk_usage(checkpoint_root).free < required:
            raise OSError(
                "Insufficient checkpoint space before save; no older model files were deleted. "
                "Use a larger checkpoint volume."
            )
        return save(manager, state, loader, step)

    upstream._checkpoints.save_state = checked_save
    identity = dict(
        recipe=spec,
        steps=a.steps,
        batch=a.batch,
        devices=a.devices,
        data=ready,
        code_sha256={f.name: digest(f) for f in sorted([*ROOT.glob("*.py"), *ROOT.glob("*.sh")])},
    )
    contract_path = cfg.checkpoint_dir / "training_contract.json"
    if a.resume:
        original = json.loads(contract_path.read_text())
        # A byte-identical run may be relocated to a larger checkpoint volume.
        original["recipe"]["checkpoint_root"] = spec["checkpoint_root"]
        if original != identity:
            raise ValueError("Resume configuration, code or inputs changed; use a new run")
        complete = [
            int(d.name)
            for d in cfg.checkpoint_dir.iterdir()
            if d.name.isdigit() and (d / "_CHECKPOINT_METADATA").is_file()
        ]
        if not complete:
            raise ValueError("No finalized checkpoint to resume")
        start_step = max(complete) + 1
        if start_step >= a.steps:
            raise ValueError("Training already reached requested steps")
    else:
        if cfg.checkpoint_dir.exists():
            raise FileExistsError(f"Run exists: {cfg.checkpoint_dir}; use --resume or a new run")
        start_step = 0
    sampler = EpochSampler(len(dataset), a.batch, spec["seed"])

    class Loader:
        def __init__(self, sharding):
            self.sharding = sharding
            if not a.resume:
                contract_path.write_text(json.dumps(identity, indent=2) + "\n")

        def data_config(self):
            return config.DataConfig(
                repo_id="xsteer-pfs/" + a.platform,
                asset_id=a.platform,
                norm_stats=stats,
                use_quantile_norm=True,
            )

        def prepare(self, step):
            t = time.monotonic()
            pair = pre.training_pair(dataset.fetch(sampler.ids(step)))
            return pair, time.monotonic() - t

        def __iter__(self):
            step = start_step
            if a.prefetch == 0:
                while True:
                    pair, prep = self.prepare(step)
                    if step % 20 == 0:
                        print(
                            f"DATA step={step} prepare_s={prep:.3f} wait_s={prep:.3f}", flush=True
                        )
                    yield jax.device_put(pair, self.sharding)
                    step += 1
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="batch-prefetch") as pool:
                queue = deque(
                    pool.submit(self.prepare, step + i) for i in range(max(1, a.prefetch))
                )
                while True:
                    t = time.monotonic()
                    pair, prep = queue.popleft().result()
                    wait = time.monotonic() - t
                    queue.append(pool.submit(self.prepare, step + max(1, a.prefetch)))
                    if step % 20 == 0:
                        print(
                            f"DATA step={step} prepare_s={prep:.3f} wait_s={wait:.3f}", flush=True
                        )
                    yield jax.device_put(pair, self.sharding)
                    step += 1

    provider.create_data_loader = lambda cfg, *, sharding, shuffle: Loader(sharding)
    print(
        "TRAIN",
        json.dumps(
            dict(
                platform=a.platform,
                condition=a.condition,
                state_input=True,
                checkpoint=str(cfg.checkpoint_dir),
                batch=a.batch,
                devices=a.devices,
                steps=a.steps,
                save_every=cfg.save_interval,
            )
        ),
        flush=True,
    )
    try:
        upstream.main(cfg)
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
