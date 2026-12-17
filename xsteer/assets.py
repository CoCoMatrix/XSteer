"""Benchmark assets that live outside git: Imitate demonstrations and generated demos.

Suites refer to them by URI. Three forms are accepted:

- ``hf://datasets/<org>/<repo>/<path>``: a file in a Hugging Face dataset repo, by default
  ``COCOMatrix/XSteer``. Downloaded once into the Hugging Face cache
  (``HF_HOME``); honours ``HF_ENDPOINT`` and ``HF_TOKEN``.
- ``file://<path>`` or a plain path: used as is.

Set ``XSTEER_ASSETS_DIR`` to a local mirror of the dataset repo (its root directory) to resolve
``hf://`` URIs without the network; ``XSTEER_ASSETS_REVISION`` pins a dataset revision (a tag or
commit) for downloads.

    from xsteer.assets import resolve
    video = resolve(obs["demo"]["uri"])        # -> local Path

    python -m xsteer.assets suites/libero/v1.0.json   # prefetch a release's demos
    python -m xsteer.assets --dir hf://datasets/COCOMatrix/XSteer/<directory>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path

HF_SCHEME = "hf://"
DEFAULT_REPO = "COCOMatrix/XSteer"


def hf_uri(path: str, repo: str = DEFAULT_REPO) -> str:
    """The hf:// URI of `path` (relative to the dataset repo root) in a dataset repo."""
    return f"{HF_SCHEME}datasets/{repo}/{path.lstrip('/')}"


def parse_hf(uri: str) -> tuple[str, str, str]:
    """hf://<type>s/<org>/<repo>/<path> -> (repo_type, repo_id, path)."""
    if not uri.startswith(HF_SCHEME):
        raise ValueError(f"not an hf:// URI: {uri}")
    parts = uri[len(HF_SCHEME) :].split("/", 3)
    if len(parts) < 4 or parts[0] not in ("datasets", "models", "spaces") or not parts[3]:
        raise ValueError(f"expected hf://datasets/<org>/<repo>/<path>, got {uri}")
    kind, org, repo, path = parts
    return kind[:-1], f"{org}/{repo}", path


def resolve(uri: str) -> Path:
    """A local path for an asset URI, downloading it if needed."""
    if uri.startswith("file://"):
        return Path(uri[len("file://") :])
    if not uri.startswith(HF_SCHEME):
        return Path(uri)
    repo_type, repo_id, path = parse_hf(uri)
    mirror = os.environ.get("XSTEER_ASSETS_DIR")
    if mirror:
        local = Path(mirror) / path
        if not local.exists():
            raise FileNotFoundError(f"{uri}: not in XSTEER_ASSETS_DIR ({local})")
        return local
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "hf:// assets need huggingface_hub: pip install 'xsteer[assets]' "
            "(or set XSTEER_ASSETS_DIR to a local copy of the dataset)"
        ) from exc
    return Path(
        hf_hub_download(
            repo_id=repo_id,
            filename=path,
            repo_type=repo_type,
            revision=os.environ.get("XSTEER_ASSETS_REVISION"),
        )
    )


def resolve_dir(uri: str) -> Path:
    """A local directory for an asset directory URI, downloading all of it if needed."""
    if not uri.startswith(HF_SCHEME):
        return resolve(uri)
    repo_type, repo_id, path = parse_hf(uri)
    path = path.rstrip("/")
    mirror = os.environ.get("XSTEER_ASSETS_DIR")
    if mirror:
        local = Path(mirror) / path
        if not local.is_dir():
            raise FileNotFoundError(f"{uri}: not in XSTEER_ASSETS_DIR ({local})")
        return local
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "hf:// assets need huggingface_hub: pip install 'xsteer[assets]' "
            "(or set XSTEER_ASSETS_DIR to a local copy of the dataset)"
        ) from exc
    root = snapshot_download(
        repo_id=repo_id,
        repo_type=repo_type,
        revision=os.environ.get("XSTEER_ASSETS_REVISION"),
        allow_patterns=[f"{path}/**"],
    )
    return Path(root) / path


def suite_uris(suite_path: Path) -> list[str]:
    """Every asset URI a suite file refers to (Imitate demos)."""
    data = json.loads(Path(suite_path).read_text())
    if isinstance(data, dict) and "tracks" in data:  # a release file: every track
        entries = [e for track in data["tracks"].values() for e in track]
    else:
        entries = data["entries"] if isinstance(data, dict) else data
    return sorted({e["demo"]["uri"] for e in entries if e.get("demo")})


def fetch(uris: Iterable[str]) -> list[Path]:
    return [resolve(uri) for uri in uris]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m xsteer.assets", description="Download the assets suites refer to."
    )
    parser.add_argument("suites", nargs="*", type=Path, help="suite JSON files")
    parser.add_argument("--dir", action="append", default=[], help="an asset directory URI")
    args = parser.parse_args(argv)
    if not args.suites and not args.dir:
        parser.error("give suite files or --dir")
    for uri in args.dir:
        print(resolve_dir(uri))
    uris = sorted({uri for suite in args.suites for uri in suite_uris(suite)})
    for i, path in enumerate(fetch(uris), 1):
        print(f"[{i}/{len(uris)}] {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
