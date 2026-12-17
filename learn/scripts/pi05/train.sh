#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
: "${PI05_OPENPI_ROOT:?Set PI05_OPENPI_ROOT to the pinned OpenPI checkout}"
PI05_PYTHON=${PI05_PYTHON:-python}
if [[ ${PI05_PPU:-0} == 1 ]]; then
  set +u
  source /usr/local/PPU_SDK/envsetup.sh cuda >/dev/null
  set -u
  export UMD_PLATFORM_TYPE=1 HGGC_DRIVER_CANDIDATE=UMD
fi
export PYTHONPATH="$REPO_ROOT/src:$PI05_OPENPI_ROOT/src:$PI05_OPENPI_ROOT/packages/openpi-client/src${PI05_EXTRA_PYTHONPATH:+:$PI05_EXTRA_PYTHONPATH}${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1} WANDB_MODE=disabled
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-"${PI05_WORK_ROOT:-$REPO_ROOT/runs/pi05}/cache/jax"}
for arg in "$@"; do
  if [[ "$arg" == --check || "$arg" == --shape-check ]]; then export JAX_PLATFORMS=cpu; fi
  if [[ "$arg" == --shape-check ]]; then export XLA_FLAGS="${XLA_FLAGS:-} --xla_force_host_platform_device_count=8"; fi
done
cd "$REPO_ROOT"
exec "$PI05_PYTHON" -u -m xsteer_learn.methods.pi05_openpi.train "$@"
