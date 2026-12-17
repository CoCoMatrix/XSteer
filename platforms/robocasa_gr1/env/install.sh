#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "usage: install.sh <install-dir>" >&2
    exit 2
fi
install_dir="$(realpath -m "$1")"
pins_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd "$pins_dir/../../.." && pwd)"
source_dir="$(dirname "$install_dir")/src"

case "$install_dir/" in
    */robocasa365/*|*/robocasa365_check/*)
        echo "Choose a dedicated RoboCasa GR1 install directory." >&2
        exit 2
        ;;
esac

source "$pins_dir/sources.env"
mkdir -p "$source_dir"
checkout() {
    local url=$1 revision=$2 destination=$3
    if [[ ! -e "$destination" ]]; then
        git init "$destination"
        git -C "$destination" remote add origin "$url"
    fi
    [[ -d "$destination/.git" ]] || return 1
    if ! git -C "$destination" cat-file -e "$revision^{commit}" 2>/dev/null; then
        git -C "$destination" fetch --depth=1 "$url" "$revision"
    fi
    git -C "$destination" checkout --detach "$revision"
}
casa="$source_dir/robocasa-gr1-tabletop-tasks"
suite="$source_dir/robosuite-gr1"
checkout https://github.com/robocasa/robocasa-gr1-tabletop-tasks.git "$ROBOCASA_REVISION" "$casa"
checkout https://github.com/ARISE-Initiative/robosuite.git "$ROBOSUITE_REVISION" "$suite"

if [[ ! -x "$install_dir/bin/python" ]]; then
    uv venv --python "$PYTHON_VERSION" "$install_dir"
fi
python="$install_dir/bin/python"
uv pip install --python "$python" --index https://download.pytorch.org/whl/cpu \
    -r "$pins_dir/requirements.txt" -e "$suite" -e "$casa" -e "$repo_dir"
uv pip check --python "$python"

bash "$pins_dir/install_assets.sh" "$casa" "$python"
