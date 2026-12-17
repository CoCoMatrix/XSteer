import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from platforms.robotwin import upstream


def test_asset_install_pins_download_and_checks_every_tree(tmp_path, monkeypatch):
    expected = tmp_path / "expected"
    (expected / "objects").mkdir(parents=True)
    (expected / "objects/mesh.glb").write_text("mesh")
    (expected / "objects/material.png").write_text("texture")

    archive = tmp_path / "objects.zip"
    with ZipFile(archive, "w") as zip_file:
        zip_file.write(expected / "objects/mesh.glb", "objects/mesh.glb")
        zip_file.write(expected / "objects/material.png", "objects/material.png")

    source = tmp_path / "source"
    source.mkdir()
    # Reuse the local ZIP so the fixture does not depend on ZIP header timestamps.
    download_options = []

    def fixture_download(**options):
        download_options.append(options)
        shutil.copyfile(archive, Path(options["local_dir"]) / archive.name)
        return options["local_dir"]

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fixture_download)
    )
    lock_path = tmp_path / "lock.json"
    lock = {
        "dataset_revision": "locked-revision",
        "asset_archives": {archive.name: upstream.sha256(archive)},
        "asset_trees": {"objects": upstream.asset_tree_sha256(expected / "objects")},
    }
    lock_path.write_text(json.dumps(lock))
    monkeypatch.setattr(upstream, "LOCK_PATH", lock_path)
    upstream.install_assets(source)
    assert download_options[0]["revision"] == "locked-revision"
    assert download_options[0]["allow_patterns"] == ["objects.zip"]
    assert (source / "assets/objects/material.png").read_text() == "texture"

    (source / "assets/objects/material.png").write_text("changed")
    with pytest.raises(RuntimeError, match="asset tree.*objects"):
        upstream.verify_asset_trees(source / "assets", lock)

    archive.write_bytes(b"another revision")
    with pytest.raises(RuntimeError, match="asset archive.*objects.zip"):
        upstream.install_assets(source)
