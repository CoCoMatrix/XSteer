#!/usr/bin/env bash
# Usage: install.sh <dir> [XSteer checkout]
set -euo pipefail
DIR=${1:?install dir}
XB=${2:-$(cd "$(dirname "$0")/../../.." && pwd)}
mkdir -p "$DIR" && cd "$DIR"
[ -d RoboLab ] || git clone https://github.com/NVlabs/RoboLab.git
cd RoboLab && git checkout dc33838 && git lfs pull
export UV_CACHE_DIR="$DIR/cache/uv"
uv sync --extra isaac50
uv pip install --no-deps -e "$XB"
echo "done: source $DIR/RoboLab/.venv/bin/activate (plus the runtime libraries, see README)"
