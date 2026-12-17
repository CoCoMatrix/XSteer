# RoboTwin environment

The Linux host needs a working NVIDIA driver, Vulkan ICD, `uv`, Git and `unzip`. From the repo root:

```bash
bash platforms/robotwin/env/install.sh /path/to/new-install
export ROBOTWIN_ROOT=/path/to/new-install/src/RoboTwin
export ROBOTWIN_PYTHON=/path/to/new-install/robotwin/bin/python
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
```

The install script pins the RoboTwin and XPolicyLab commits and the Hugging Face dataset revision. Before extraction it verifies the
SHA-256 of the three official asset archives; after extraction it verifies the complete `assets/objects`, `assets/embodiments` and `assets/background_texture`
directories, and checks the generated local robot configuration. The hashes are recorded in the [unified lock file](../tasks/upstream.lock.json).
Generated Semantic meshes are cached by default in `$XSTEER_DATA/robotwin/cache/semantic-assets`; when `XSTEER_DATA` is not set,
this repo's `data/` directory is used. Another cache directory can be specified with `ROBOTWIN_SEMANTIC_CACHE`.
The Python 3.10 environment includes the Instruct and offline replay dependencies. On Linux, the PyPI `torch==2.4.1` uses CUDA 12.1,
and the package metadata matches the replay lock. `setuptools==80.9.0` provides `pkg_resources` for SAPIEN.

```bash
platforms/robotwin/env/run_instruct.sh -m pytest -q platforms/robotwin/tests
platforms/robotwin/env/run_instruct.sh scripts/check_task.py \
  --platform robotwin --entry RT-SPA-001 RT-REB-001 --seeds 2
```

Policy execution keeps the time parameterization of joint trajectories.
The development expert uses MPLib; the full planner is initialized when the expert runs.
