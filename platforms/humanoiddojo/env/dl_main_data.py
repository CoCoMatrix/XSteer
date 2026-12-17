"""Download the HumanoidDojo Main training episodes listed in the benchmark's file manifest.

Usage: python dl_main_data.py <HUMANOIDDOJO_HOME> [pattern ...]   (default pattern: /50hz/)

Files are verified against the manifest's size and sha256. Set HF_ENDPOINT to use a mirror.
"""

import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HOME = sys.argv[1]
MANIFESTS = os.path.join(HOME, "HumanoidDojo-Benchmark/datasets/v1.0")
ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
with open(os.path.join(MANIFESTS, "manifest.json")) as handle:
    REVISION = json.load(handle)["revision"]
with open(os.path.join(MANIFESTS, "files.json")) as handle:
    FILES = json.load(handle)["files"]
PATTERNS = sys.argv[2:] or ["/50hz/"]
SELECTED = sorted(
    (k for k in FILES if k.startswith("Humanoid-Main ") and any(p in k for p in PATTERNS)),
    key=lambda k: ("/meta/" not in k, k),
)


def local_path(rel):
    quoted = "/".join(urllib.parse.quote(part, safe="-_.") for part in rel.split("/"))
    return os.path.join(HOME, "data/dataset", quoted)


def fetch(rel, attempts=30):
    out, row = local_path(rel), FILES[rel]
    if os.path.exists(out) and os.path.getsize(out) == row["bytes"]:
        return 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    url = (
        f"{ENDPOINT}/datasets/HumanoidLab/HumanoidDojo/resolve/{REVISION}/"
        f"{urllib.parse.quote(rel, safe='/')}"
    )
    for attempt in range(attempts):
        try:
            # Some mirrors reject urllib's default User-Agent.
            request = urllib.request.Request(url, headers={"User-Agent": "curl/8.5.0"})
            with urllib.request.urlopen(request, timeout=180) as response:
                data = response.read()
            if len(data) == row["bytes"] and hashlib.sha256(data).hexdigest() == row["sha256"]:
                with open(out + ".part", "wb") as handle:
                    handle.write(data)
                os.replace(out + ".part", out)
                return 0
            print("checksum mismatch", rel, flush=True)
        except OSError as error:
            print("download error", rel, error, flush=True)
        time.sleep(3 + attempt * 2)
    return 1


if __name__ == "__main__":
    with ThreadPoolExecutor(8) as pool:
        failed = sum(pool.map(fetch, SELECTED))
    print("done", len(SELECTED), "failed", failed, flush=True)
    sys.exit(1 if failed else 0)
