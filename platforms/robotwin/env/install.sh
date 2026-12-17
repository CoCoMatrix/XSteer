#!/usr/bin/env bash
# Install RoboTwin and official assets into a new directory.
set -euo pipefail
if [[ $# != 1 ]]; then
  echo "usage: install.sh <new-dir>" >&2
  exit 2
fi
root=$(realpath -m "$1")
repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
lock="$repo/platforms/robotwin/tasks/upstream.lock.json"
if [[ -e "$root" || -L "$root" ]]; then
  echo "Choose a new install directory: $root" >&2
  exit 2
fi
mkdir -p "$root/src"
upstream="$root/src/RoboTwin"
commit=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["upstream_commit"])' "$lock")
git init "$upstream"
git -C "$upstream" fetch --depth=1 https://github.com/RoboTwin-Platform/RoboTwin.git "$commit"
git -C "$upstream" checkout --detach FETCH_HEAD
git -C "$upstream" submodule update --init --depth 1 XPolicyLab
uv venv --python 3.10 "$root/robotwin"
python="$root/robotwin/bin/python"
# The Linux PyPI build reports metadata 2.4.1 and installs the CUDA 12.1 runtime.
uv pip install --python "$python" --default-index https://pypi.org/simple \
  -r "$upstream/scripts/requirements.txt" \
  -r "$repo/platforms/robotwin/env/requirements-semantic.txt" \
  -r "$repo/platforms/robotwin/env/raw-replay.txt" \
  torchvision==0.19.1 setuptools==80.9.0 -e "$repo[dev,canvas]"
"$python" -m platforms.robotwin.upstream --install-assets "$upstream"
uv pip check --python "$python"
printf 'export ROBOTWIN_ROOT=%q\nexport ROBOTWIN_PYTHON=%q\n' "$upstream" "$python"
printf '%s\n' 'Set VK_ICD_FILENAMES to the host NVIDIA Vulkan ICD before running.'
