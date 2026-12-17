#!/usr/bin/env bash
set -euo pipefail

casa="${1:?usage: install_assets.sh <robocasa-gr1-checkout>}"
pins_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
assets="$casa/robocasa/models/assets"
cache="$casa/.git/gr1-assets"
mkdir -p "$cache"
exec 9>"$cache/install.lock"
flock 9

fetch_archive() {
    local repo=$1 revision=$2 path=$3 sha=$4
    local archive="$cache/${path##*/}"
    local url="https://huggingface.co/datasets/$repo/resolve/$revision/$path"
    if [[ "$repo" == https://* ]]; then
        url="$repo"
    fi

    if [[ ! -f "$archive" ]]; then
        curl --fail --silent --show-error --location --retry 6 --retry-all-errors \
            --connect-timeout 20 --speed-time 90 --speed-limit 4096 \
            --continue-at - --output "$archive.part" "$url"
        if ! printf '%s  %s\n' "$sha" "$archive.part" | sha256sum --check --status; then
            echo "Checksum mismatch for $url" >&2
            rm -f "$archive.part"
            return 1
        fi
        mv "$archive.part" "$archive"
    fi
    printf '%s  %s\n' "$sha" "$archive" | sha256sum --check
}

pids=()
while read -r repo revision path sha _; do
    [[ -z "$repo" || "$repo" == \#* ]] && continue
    [[ -f "$cache/$sha.installed" ]] && continue
    fetch_archive "$repo" "$revision" "$path" "$sha" &
    pids+=("$!")
done < "$pins_dir/assets.tsv"

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
if (( failed )); then
    echo "An asset archive failed to download or verify." >&2
    exit 1
fi

while read -r repo revision path sha target; do
    [[ -z "$repo" || "$repo" == \#* ]] && continue
    [[ -f "$cache/$sha.installed" ]] && continue
    mkdir -p "$assets/$target"
    unzip -oq "$cache/${path##*/}" -d "$assets/$target"
    touch "$cache/$sha.installed"
done < "$pins_dir/assets.tsv"

# The GR1 loader reads bounding sites while the aigen release uses reg_bbox.
"${2:-python3}" "$pins_dir/prepare_aigen.py" "$assets/objects/aigen_objs"
