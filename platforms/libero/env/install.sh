#!/usr/bin/env bash
# Install independent evaluation and raw-demo replay environments.
set -euo pipefail
dest=${1:?Usage: install.sh NEW_DIRECTORY OFFICIAL_RAW_REVISION_DIRECTORY}
raw=${2:?Provide the raw directory containing libero_spatial/, libero_object/, libero_goal/, libero_10/}
here=$(cd "$(dirname "$0")" && pwd)
bench=$(cd "$here/../../.." && pwd)
test -d "$raw/libero_goal"
raw=$(realpath "$raw")
mkdir -p "$dest"
dest=$(realpath "$dest")

clone_at() {
    if ! test -d "$3/.git"; then git clone --no-checkout "$1" "$3"; fi
    git -C "$3" checkout --detach "$2"
}
clone_at https://github.com/sylvestf/LIBERO-plus 4976dc30028e805ff8094b55501d532c48fec182 "$dest/plus"
clone_at https://github.com/RLinf/LIBERO 0c5e40cc4ae63e09c14e7df6f74481e9ee8585f7 "$dest/original"
if git -C "$dest/plus" apply --check "$here/plus-numpy.patch" 2>/dev/null; then
    git -C "$dest/plus" apply "$here/plus-numpy.patch"
else
    git -C "$dest/plus" apply --reverse --check "$here/plus-numpy.patch"
fi
# Plus omits the outer package marker, so setuptools otherwise installs no modules.
touch "$dest/plus/libero/__init__.py"
for flavor in plus original; do
    case "$flavor" in
        plus) py_version=3.10.16; torch_version=2.5.1+cpu ;;
        original) py_version=3.10.16; torch_version=2.7.1+cpu ;;
    esac
    if ! test -x "$dest/$flavor-env/bin/python"; then
        uv venv --python "$py_version" "$dest/$flavor-env"
    fi
    py="$dest/$flavor-env/bin/python"
    uv pip install --python "$py" --index-url https://download.pytorch.org/whl/cpu "torch==$torch_version"
    uv pip install --python "$py" -r "$here/$flavor-requirements.txt"
    # Replay imports robomimic utilities, not its learning stack or EGL probe build.
    if [[ "$flavor" == original ]]; then
        uv pip install --python "$py" --no-deps robomimic==0.2.0
    fi
    # Original LIBERO pins NumPy 1.22; its native replay is verified in that environment.
    # The portable output package also reproduces in the standard XSteer core environment.
    uv pip install --python "$py" --no-deps -e "$dest/$flavor" -e "$bench"
    mkdir -p "$dest/$flavor-config"
    "$py" - "$dest/$flavor" "$dest/$flavor-config" "$raw" <<'PY'
from pathlib import Path
import sys, yaml
repo, config, raw = map(Path,sys.argv[1:])
base = repo/'libero/libero'
config.joinpath('config.yaml').write_text(yaml.safe_dump(dict(
    benchmark_root=str(base),assets=str(base/'assets'),bddl_files=str(base/'bddl_files'),
    init_states=str(base/'init_files'),datasets=str(raw))))
PY
done
