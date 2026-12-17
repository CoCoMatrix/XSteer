"""Validate the pinned RoboTwin checkout and official assets."""

import argparse
import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


LOCK_PATH = Path(__file__).parent / "tasks/upstream.lock.json"
ASSET_REPOSITORY = "TianxingChen/RoboTwin2.0"


def asset_tree_sha256(directory):
    """Hash sorted relative paths and file contents, independent of install location."""
    if not directory.is_dir() or directory.is_symlink():
        raise RuntimeError(f"Missing or invalid RoboTwin asset tree: {directory}")
    digest = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise RuntimeError(f"Unexpected symlink in RoboTwin asset tree: {path}")
        if path.is_file():
            digest.update(path.relative_to(directory).as_posix().encode("utf-8"))
            digest.update(b"\0")
            digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def verify_asset_trees(assets, lock):
    for name, expected in lock["asset_trees"].items():
        tree = assets / name
        if asset_tree_sha256(tree) != expected:
            raise RuntimeError(f"Modified RoboTwin asset tree: {tree}")


def install_assets(root):
    from huggingface_hub import snapshot_download

    lock = json.loads(LOCK_PATH.read_text())
    assets = root / "assets"
    assets.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".download-", dir=assets) as download:
        snapshot_download(
            repo_id=ASSET_REPOSITORY,
            repo_type="dataset",
            token=False,
            revision=lock["dataset_revision"],
            allow_patterns=list(lock["asset_archives"]),
            local_dir=download,
            max_workers=1,
        )
        for name, expected in lock["asset_archives"].items():
            archive = Path(download) / name
            if not archive.is_file() or sha256(archive) != expected:
                raise RuntimeError(f"Missing or modified RoboTwin asset archive: {name}")
        for name in lock["asset_archives"]:
            subprocess.run(["unzip", "-oq", str(Path(download) / name), "-d", assets], check=True)
        verify_asset_trees(assets, lock)
    print(f"Verified {len(lock['asset_archives'])} RoboTwin asset archives and extracted trees")


def verify_upstream(root):
    lock = json.loads(LOCK_PATH.read_text())
    for directory, expected in (
        (root, lock["upstream_commit"]),
        (root / "XPolicyLab", lock["xpolicylab_commit"]),
    ):
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True)
        if commit.strip() != expected:
            raise RuntimeError(
                f"Expected checkout {expected} at {directory}; found {commit.strip()}"
            )
    for relative, expected in lock["files"].items():
        path = root / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Missing or modified RoboTwin file: {path}")
    return len(lock["files"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("--install-assets", action="store_true")
    args = parser.parse_args()
    root = args.upstream.resolve()
    if args.install_assets:
        install_assets(root)
        subprocess.run(
            [sys.executable, "scripts/update_embodiment_config_path.py"], cwd=root, check=True
        )
        for template in (root / "assets/embodiments").rglob("*_tmp.yml"):
            expected = template.read_text().replace("${ASSETS_PATH}", str(root))
            expected = expected.replace("$ASSETS_PATH", str(root))
            config = template.with_name(template.name.removesuffix("_tmp.yml") + ".yml")
            if not config.is_file() or config.read_text() != expected:
                raise RuntimeError(f"Missing or modified relocated RoboTwin config: {config}")
    count = verify_upstream(root)
    packages = json.loads(LOCK_PATH.read_text())["packages"]
    for name, expected in packages.items():
        installed = version(name)
        if installed != expected:
            raise RuntimeError(f"Expected {name}=={expected}; found {installed}")
    print(f"Verified {count} RoboTwin source and asset files and {len(packages)} package pins")


if __name__ == "__main__":
    main()
