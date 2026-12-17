# π0.5 model environment

Training uses the pinned OpenPI commit `215abfb217dbac7d5f1273282331b9b1866c0479`. Use its locked JAX, Flax, Orbax, and PyTorch dependencies; do not install the model stack into the core simulation environment. This repository's `pi05` extra only contains data-reading dependencies and does not replace JAX.

## Example configuration

Run from the `xsteer_learn` root, using an existing environment without modifying packages in a shared environment:

```bash
export PI05_OPENPI_ROOT=<path/to/openpi>
export PI05_PYTHON=<path/to/model-env/bin/python>
export PI05_PPU=1
export PI05_EXTRA_PYTHONPATH=<extra/import/paths>
export PI05_PREPARED_ROOT=<path/to/prepared>
export PI05_BASE_PARAMS=<path/to/pi05_base/params>
export PI05_CHECKPOINT_ROOT=<path/to/output/checkpoints>
export PI05_WORK_ROOT=<path/to/output/pi05>
export OPENPI_DATA_HOME=<path/to/openpi-cache>

bash scripts/pi05/train.sh --config configs/pi05_openpi/libero_subtask.yaml --check
```

`PI05_PPU=1` sources the installed PPU SDK; it does not install anything. Training jobs need the same SDK, Python, model, and data mounts as this environment. On ordinary NVIDIA nodes, do not set this option; set `PI05_PYTHON` to your own CUDA environment.

## Other machines

1. In a separate model environment, install the dependencies from the OpenPI lock file and the JAX backend matching your device.
2. Install `openpi` and `openpi-client` from that checkout, plus this repository's `.[pi05]`; the benchmark core package `xsteer` must also be importable.
3. Point `PI05_OPENPI_ROOT` at a clean source tree of the pinned version; it provides the original `scripts/train.py`. Third-party source code is not included in this branch.
4. Set the paths for prepared data, base weights, checkpoint output, and the tokenizer download cache. Offline environments must cache the PaliGemma tokenizer in advance.
5. Run `--check` first. Eight-GPU training is managed by one Python process; do not use `torchrun`.

The CUDA inference environment for the existing v2 checkpoints is Python 3.11, JAX/JAXlib 0.5.3, Flax 0.10.2, Orbax 0.11.13, NumPy 1.26.4; this is a record of the existing environment, not a one-step install recipe for all hardware. PPU uses a separate vendor-compatible environment.
