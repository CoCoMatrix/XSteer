#!/usr/bin/env bash
# Run from any directory, without writing to the upstream RoboTwin checkout.
set -euo pipefail
instruct_repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export ROBOTWIN_ROOT="${ROBOTWIN_ROOT:?Set ROBOTWIN_ROOT to the pinned RoboTwin checkout}"
instruct_python="${ROBOTWIN_PYTHON:?Set ROBOTWIN_PYTHON to the RoboTwin venv Python}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-/usr/share/vulkan/icd.d/nvidia_icd.json}"
if [[ ! -r "$VK_ICD_FILENAMES" ]]; then
  echo "Set VK_ICD_FILENAMES to a readable NVIDIA Vulkan ICD file" >&2
  exit 2
fi
export PYTHONPATH="$instruct_repo_root${PYTHONPATH:+:$PYTHONPATH}"
cd "$instruct_repo_root"
exec "$instruct_python" "$@"
