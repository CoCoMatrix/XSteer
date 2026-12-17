#!/usr/bin/env bash
# Usage: bash platforms/dexjoco/env/install.sh /path/to/venv /path/to/dexjoco-v1.1
set -euo pipefail
venv_dir=${1:?virtual environment path required}
native_dir=${2:?DexJoCo v1.1 source checkout required}
repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
revision=$(git -c safe.directory="$native_dir" -C "$native_dir" rev-parse HEAD)
case "$revision" in a02e9cf38b40ab60521ac2d5d139de1dea7b54b9) ;; *) echo "Expected pinned DexJoCo v1.1 commit, found $revision" >&2; exit 1;; esac
python3 -m venv "$venv_dir"
"$venv_dir/bin/python" -m pip install -r "$repo_dir/platforms/dexjoco/env/requirements.lock.txt"
"$venv_dir/bin/python" -m pip install --no-deps -e "$repo_dir"
# Native package has optional dependencies unused by the simulation-only path.
"$venv_dir/bin/python" - "$native_dir/src" <<'PY'
import site, sys
from pathlib import Path
Path(site.getsitepackages()[0], 'dexjoco_native.pth').write_text(str(Path(sys.argv[1]).resolve()) + '\n')
PY
