"""Reuse the verified task-level UMT5 cache from the previous LIBERO attempt."""
import hashlib
import json
import os
import shutil
from pathlib import Path



def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest(stream)


def _digest(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(8 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def main():
    work = Path(os.environ["W"])
    source = work / "manifest/instructions.json"
    dest = Path(os.environ["INPUT_RUN"]) / "text_cache"
    bundle, marker = dest / "libero_tasks.pt", dest / "COMPLETE.json"
    local = work / "libero_tasks.pt"
    record = json.loads(marker.read_text())
    if not local.is_file():
        shutil.copyfile(bundle, local)
    assert sha256(source) == record["instructions_sha256"] and sha256(local) == record["bundle_sha256"]
    print("TEXT_CACHE_VERIFIED", record["tasks"], record["bundle_sha256"], flush=True)


if __name__ == "__main__":
    main()
