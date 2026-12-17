# Reproducing the RoboDojo environment

Current verified environment: Linux x86_64, Python 3.11.16, Isaac Sim 5.1.0.0,
PyTorch 2.7.0+cu128, RTX PRO 5000 72GB, driver 580.126.09.
For the exact source SHAs, asset revisions and patch checksums, see [sources.lock.json](sources.lock.json).
This environment has completed official / adapter comparison runs and dependency consistency checks; the installation steps below were compiled from the installed environment
and have not yet been accepted by a from-scratch reinstall on a second clean machine. `environment.yml` only creates the Python environment.

## 1. Source and patches

Replace the three absolute paths below; the two developers should each have their own XSteer / RoboDojo worktrees.
The system must provide an NVIDIA driver, Python 3.11, Git, CMake, a C++ compiler and the `ffmpeg` executable.
If upstream XPolicyLab requires GitHub authentication, use a personal credential manager; do not write tokens into the repo.

```bash
export XSTEER_REPO=/path/to/XSteer
export ROBODOJO_REPO=/path/to/RoboDojo
export ROBODOJO_VENV=/path/to/venvs/robodojo
export ROBODOJO_ENV="$XSTEER_REPO/platforms/robodojo/env"

git clone https://github.com/RoboDojo-Benchmark/RoboDojo.git "$ROBODOJO_REPO"
git -C "$ROBODOJO_REPO" checkout fbfbbcb3801397fa00dcffaef3ca64d97c3fe76f
git -C "$ROBODOJO_REPO" submodule update --init --recursive
git -C "$ROBODOJO_REPO" submodule status

git -C "$ROBODOJO_REPO" apply --check "$ROBODOJO_ENV/patches/robodojo-interface.patch"
git -C "$ROBODOJO_REPO" apply "$ROBODOJO_ENV/patches/robodojo-interface.patch"
git -C "$ROBODOJO_REPO/third_party/IsaacLab" apply --check "$ROBODOJO_ENV/patches/isaaclab-starlette.patch"
git -C "$ROBODOJO_REPO/third_party/IsaacLab" apply "$ROBODOJO_ENV/patches/isaaclab-starlette.patch"
```

`submodule update` uses the SHAs recorded by the main repo, which must match the lock file. Do not use `--remote`;
the upstream `scripts/install.sh` updates submodules, so installation is done explicitly here. Do not apply patches again to an already patched worktree;
`git apply --reverse --check <patch>` can check whether a patch is currently present.

Patch purposes: RoboDojo injects an external action entry point and releases old camera resources on repeated reset; IsaacLab changes the Starlette
constraint to 0.45.3 to match the FastAPI bundled with Isaac Sim. There is no need to copy the entire local RoboDojo source directory.

## 2. Python dependencies

`runtime-freeze.txt` is a snapshot of the third-party packages of the running environment, with local paths and editable packages removed;
source package versions are pinned by `sources.lock.json`. `constraints.txt` records the key compatibility constraints.
Isaac Sim is large, so leave enough local disk space before installing; a local SSD is recommended, with run data archived to shared storage afterwards.

```bash
python3.11 -m venv "$ROBODOJO_VENV"
source "$ROBODOJO_VENV/bin/activate"
export PYTHONNOUSERSITE=1
python -m pip install -r "$ROBODOJO_ENV/runtime-freeze.txt" \
  -c "$ROBODOJO_ENV/constraints.txt" \
  --extra-index-url https://pypi.nvidia.com \
  --extra-index-url https://download.pytorch.org/whl/cu128
python -m pip install -c "$ROBODOJO_ENV/runtime-freeze.txt" \
  -e "$ROBODOJO_REPO/third_party/IsaacLab/source/isaaclab" \
  -e "$ROBODOJO_REPO/third_party/IsaacLab/source/isaaclab_assets" \
  -e "$ROBODOJO_REPO/third_party/IsaacLab/source/isaaclab_tasks" \
  -e "$ROBODOJO_REPO/third_party/curobo[cu12]" --no-build-isolation
python -m pip install -c "$ROBODOJO_ENV/runtime-freeze.txt" -e "$XSTEER_REPO[dev,canvas]"
python -m pip check
```

An existing environment managed by `uv` has no pip module installed; when reusing it there is no need to reinstall, and
`uv pip check --python ~/venvs/robodojo/bin/python` checks consistency.
The system `ffmpeg` differs from the pip `ffmpeg` package; video output requires the former.

## 3. Assets: fixed lists per task and layout

[assets-stack-bowls.json](assets-stack-bowls.json) pins 330 files and their upstream checksum information.
It only covers ARX X5, `stack_bowls`, layout set 0 / index 0, and cannot be used to claim that all task assets are installed.
Download the assets from Hugging Face with RoboDojo's own script, pinned to the revision this
repository was validated with, from the RoboDojo repo root:

```bash
HF_REVISION=1127bda94f172d757386945af3eb3a6754d1a4e6 bash scripts/init_assets.sh
```

`assets-stack-blocks.json` additionally lists the 10 incremental files (about 27.4 MB) required by layout set 0 / index 0 of the official `stack_blocks`;
shared environment assets continue to come from `assets-stack-bowls.json`.
By default the script below verifies / fetches both lists. Without a shared mount, the same subset can also be downloaded at the pinned revision.
The command below does not re-download files that are already valid; LFS content is verified by SHA-256, and ordinary Git blobs by SHA-1.

The first own task, `classify_objects_semantic`, also needs the 41 files in `assets-classify-objects-semantic.json`.
When running it, append that file name to the `manifests` list below; the two pilot layouts themselves
are packaged with the platform code and do not overwrite the official layouts in the shared asset directory.

`fill_pen_holder_semantic` additionally uses the 13 files of `assets-fill-pen-holder-semantic.json`.
When running that task, append it to `manifests`; its two pilot layouts are likewise packaged with the platform code.

`hang_mugs_semantic` uses the 18 files of `assets-hang-mugs-semantic.json` (including the original mug control assets).
Append this list likewise when running; its two derived layouts replace only one mug and keep the official initialization poses.

`organize_table_semantic` uses the 39 files of `assets-organize-table-semantic.json`.
Append this list when running; the two layouts come from official seeds 0 and 1; seed 1 only moves the alarm clock 12 cm to the left to clear the keyboard target area.
If downloading large files on the server is unreliable, download them locally and transfer them to the same relative path; the digests must still be verified file by file on the server.

`deposit_coin_semantic` uses the 10 files of `assets-deposit-coin-semantic.json`.
It reuses the original coin and small cradle, copying a set 10 cm apart; the silver coin only overrides the instance material, and the original asset files are unchanged.

Motion tasks append lists per the table below; shared dependencies such as the ARX and tabletop still reuse `assets-stack-bowls.json`.
Each task's `layouts/<task_id>/<index>.json` is a raw byte copy of the corresponding file of official eval set 0;
with the user's approval in this round, coin deposit uses file 2, key and charger use file 1, and the others still use file 0.
Pilot seed 0 is mapped explicitly to that file, not inferred from the enumeration order of installed files; the task ID is unchanged.
The adjacent `<task_id>.sources.json` records the source, SHA-256, list dependencies and the single runtime scene change.
At runtime the verified parent-task SeedManager and digest checks are kept; do not write raised coordinates back into the official layouts.

| Motion task | Incremental asset list | Incremental files |
|---|---|---:|
| deposit_coin_motion | `assets-deposit-coin-motion.json` | 10 |
| hang_mugs_motion | `assets-hang-mugs-motion.json` | 15 |
| insert_key_motion | `assets-insert-key-motion.json` | 8 |
| plug_in_charger_motion | `assets-plug-in-charger-motion.json` | 9 |
| put_bottles_into_dustbin_motion | `assets-put-bottles-into-dustbin-motion.json` | 18 |
| sort_nesting_dolls_by_size_motion | `assets-sort-nesting-dolls-by-size-motion.json` | 18 |
| stack_bowls_motion | `assets-stack-bowls-motion.json` (declaration of an existing layout) | 1 (no new assets) |
| push_T_motion | `assets-push-T-motion.json` | 9 |

Since 2026-11-29, Spatial -a and Motion entries have additional evaluation seeds: the seed-to-layout-file mapping is written in
`seeds` of `layouts/<task_id>.sources.json` (byte copies of official eval set 0 files, or jittered layouts `g<seed>.json` that record their source and displacement),
read and SHA-256-verified by `tasks/_seed_layouts.py`. The 19 object instances used by the new layouts are listed separately in
`assets-seeds50-spatial-motion.json` (56 files), installed the same way as above.

The Motion incremental lists use measured SHA-256; the verification below supports both these and the upstream Git/LFS digests.
Install into a personal, separate asset directory; the original shared assets are read-only. If an existing file does not match, investigate its source first; do not overwrite it directly.

```bash
python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

from huggingface_hub import hf_hub_download

env_dir = Path(os.environ['ROBODOJO_ENV'])
manifests = [json.loads((env_dir / name).read_text()) for name in
             ('assets-stack-bowls.json', 'assets-stack-blocks.json')]
assert len({m['revision'] for m in manifests}) == 1
manifest = {'revision': manifests[0]['revision'],
            'files': [item for m in manifests for item in m['files']]}
root = Path(os.environ['ROBODOJO_REPO'])
for item in manifest['files']:
    target = root / item['rfilename']
    def valid():
        if not target.is_file() or target.stat().st_size != item['size']:
            return False
        data = target.read_bytes()
        sha256 = item.get('sha256') or (item.get('lfs') or {}).get('sha256')
        if sha256:
            return hashlib.sha256(data).hexdigest() == sha256
        blob = f'blob {len(data)}\0'.encode() + data
        return hashlib.sha1(blob).hexdigest() == item['blobId']
    if not valid():
        if target.exists():
            raise RuntimeError(f"Existing asset differs; preserve and inspect it: {target}")
        hf_hub_download('RoboDojo-Benchmark/RoboDojo', item['rfilename'],
                        repo_type='dataset', revision=manifest['revision'],
                        local_dir=root)
    if not valid():
        raise RuntimeError(f"Asset checksum failed: {target}")
print(f"Verified {len(manifest['files'])} assets")
PY
cd "$ROBODOJO_REPO"
python utils/update_embodiment_config_path.py
```

The last step generates the robot config containing the current absolute asset path; rerun it after moving the asset directory.
Objects, layouts and textures needed by new tasks should be added to asset lists separately, keeping the same pinned revision or recording the reason for an upgrade.
Do not commit assets, training data, videos, checkpoints or generated machine-specific absolute-path configs to Git.

## 4. Running and verification

In a runtime environment where the NVIDIA software license has been accepted, set the following variables; `PYTHONPATH` explicitly points to this branch's worktree,
especially when multiple XSteer worktrees have been created on the same machine.

```bash
source "$ROBODOJO_VENV/bin/activate"
export OMNI_KIT_ACCEPT_EULA=YES
export ACCEPT_EULA=Y
export PYTHONNOUSERSITE=1
export PYTHONPATH="$XSTEER_REPO:$ROBODOJO_REPO:$ROBODOJO_REPO/XPolicyLab"
cd "$XSTEER_REPO"
python -m pytest -q platforms/robodojo/tests/test_adapter_contract.py
cd "$ROBODOJO_REPO"
```

Then run the separate-process comparison commands in the [platform README](../README.md). Ordinary CPU pytest skips the Isaac
smoke; these skips do not count as simulation acceptance. There is currently a semantic sorting pilot suite; for real verification see the standalone scripts and artifacts.

One container failed to initialize the system GLX Vulkan ICD, and ran normally with the NVIDIA EGL ICD.
Use the in-repo `nvidia_egl_icd.json` only for the same kind of failure:

```bash
export VK_ICD_FILENAMES="$ROBODOJO_ENV/nvidia_egl_icd.json"
export VK_DRIVER_FILES="$VK_ICD_FILENAMES"
```

This requires that `libEGL_nvidia.so.0` can already be loaded in the container; it is not a substitute for installing the driver.


If it hangs in the native `reload_envs → sim_step` with GPU utilization at 0, do not immediately conclude a PhysX deadlock.
In this round both official and adapter runs hit this: the native backtrace showed the USD resolver waiting in
`omniClientWait` to download NVIDIA online MDL materials, because an old SSH forward on the server occupied the proxy port but could not forward.
After restoring the original proxy, the process continued to completion. The Hugging Face lists here do not include all NVIDIA online
dependencies referenced inside USD, so the runtime machine still needs to reach these resources through its configured proxy. The issue was not worked around by changing materials or physics parameters.

Motion-specific lists are uniformly named `assets-<base-task>-motion.json`, distinct from `-semantic.json`. Layouts follow the same directory rules: `layouts/<task_motion>/<index>.json` and `layouts/<task_motion>.sources.json`. `assets-stack-bowls.json` holds shared base dependencies such as the robot and tabletop, and is not a particular Motion variant.
