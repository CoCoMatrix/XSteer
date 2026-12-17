"""Fetch/check pinned shared ARX assets and deposit_coin_motion inputs (no simulator)."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item["size"]:
        return False
    data = path.read_bytes()
    sha = item.get("sha256") or item.get("lfs", {}).get("sha256")
    if sha:
        return hashlib.sha256(data).hexdigest() == sha
    return hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == item["blobId"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robodojo-root", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    manifest_dir = Path(__file__).resolve().parents[1] / "env"
    manifest = json.loads((manifest_dir / "assets-deposit-coin-motion.json").read_text())
    base = json.loads((manifest_dir / manifest["base_manifest"]).read_text())
    assert manifest["revision"] == base["revision"]
    files = {item["rfilename"]: item for item in base["files"] + manifest["files"]}
    failed = []
    for name, item in files.items():
        path = args.robodojo_root / name
        if not valid(path, item) and not args.verify_only:
            if path.exists():
                raise RuntimeError(
                    f"Existing file differs from pinned asset; preserve/move it: {path}"
                )
            from huggingface_hub import hf_hub_download

            hf_hub_download(
                manifest["repo"],
                name,
                repo_type=manifest["repo_type"],
                revision=manifest["revision"],
                local_dir=args.robodojo_root,
            )
        if not valid(path, item):
            failed.append(name)
    if failed:
        print("Missing/invalid assets:\n" + "\n".join(failed))
        return 1
    print(f"Verified {len(files)} pinned assets")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
