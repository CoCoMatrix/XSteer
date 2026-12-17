"""Pin the existing LIBERO latent files and stage their exact bytes on each host."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pin", "stage"])
    p.add_argument("source", type=Path)
    p.add_argument("manifest", type=Path)
    p.add_argument("--dest", type=Path)
    p.add_argument("--digest")
    args = p.parse_args()
    names = [f"{i:04}.pt" for i in range(2000)]
    if args.mode == "pin":
        if sorted(p.name for p in args.source.glob("*.pt")) != names:
            raise ValueError("Expected exactly the 2,000 canonical LIBERO episodes")
        def inspect(name):
            path = args.source / name
            return dict(name=name, bytes=path.stat().st_size, sha256=sha(path))
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(inspect, names))
        if not all(r["bytes"] > 0 for r in rows):
            raise ValueError("Empty episode")
        raw = json.dumps(rows, separators=(",", ":")).encode()
        if args.manifest.exists():
            if args.manifest.read_bytes() != raw:
                raise ValueError("Existing manifest differs from the source")
        else:
            with args.manifest.open("xb") as out:
                out.write(raw)
        print("PINNED", len(rows), sum(r["bytes"] for r in rows), sha(args.manifest))
        return
    if sha(args.manifest) != args.digest:
        raise ValueError("Unexpected pinned manifest")
    rows = json.loads(args.manifest.read_bytes())
    if [r["name"] for r in rows] != names or not all(r["bytes"] > 0 for r in rows):
        raise ValueError("Unexpected episode inventory")
    args.dest.mkdir()
    if shutil.disk_usage(args.dest).free < sum(r["bytes"] for r in rows):
        raise OSError("Insufficient node-local space for LIBERO latents")

    def stage(row):
        dest = args.dest / row["name"]
        tmp = dest.with_suffix(".partial")
        shutil.copyfile(args.source / row["name"], tmp)
        if tmp.stat().st_size != row["bytes"] or sha(tmp) != row["sha256"]:
            raise ValueError(f"Node copy differs for {dest.name}")
        tmp.rename(dest)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(stage, rows))
    print("NODE_LATENTS_VERIFIED", len(rows), args.digest, flush=True)


if __name__ == "__main__":
    main()
