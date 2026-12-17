"""Asset URIs: parsing, local mirrors and the released Imitate suites."""

import json
from pathlib import Path

import pytest

from xsteer import assets
from xsteer.schema.suite import Track, load_suite

ROOT = Path(__file__).resolve().parents[1]


def test_hf_uri_round_trip():
    uri = assets.hf_uri("imitate/eval/robotwin/robot/RT-COMP-001.mp4")
    assert uri == "hf://datasets/COCOMatrix/XSteer/imitate/eval/robotwin/robot/RT-COMP-001.mp4"
    assert assets.parse_hf(uri) == (
        "dataset",
        "COCOMatrix/XSteer",
        "imitate/eval/robotwin/robot/RT-COMP-001.mp4",
    )
    with pytest.raises(ValueError):
        assets.parse_hf("hf://datasets/COCOMatrix")


def test_resolve_local_paths_and_mirror(tmp_path, monkeypatch):
    assert assets.resolve("/data/demo.mp4") == Path("/data/demo.mp4")
    assert assets.resolve("file:///data/demo.mp4") == Path("/data/demo.mp4")
    video = tmp_path / "imitate" / "eval" / "x" / "robot" / "a.mp4"
    video.parent.mkdir(parents=True)
    video.write_bytes(b"mp4")
    monkeypatch.setenv("XSTEER_ASSETS_DIR", str(tmp_path))
    assert assets.resolve(assets.hf_uri("imitate/eval/x/robot/a.mp4")) == video
    with pytest.raises(FileNotFoundError):
        assets.resolve(assets.hf_uri("imitate/eval/x/robot/missing.mp4"))


@pytest.mark.parametrize(
    "path",
    [
        f"{p}#{t}"
        for p in sorted(ROOT.glob("suites/*/v1.0.json"))
        for t in ("imitate", "imitate_human")
    ],
    ids=lambda p: p.split("/")[-2] + "-" + p.split("#")[1],
)
def test_released_imitate_suites_point_at_hf_assets(path):
    suite = load_suite(path)
    assert suite.entries
    for entry in suite.entries:
        assert entry.track == Track.IMITATE and entry.demo is not None
        repo_type, repo, file = assets.parse_hf(entry.demo.uri)
        assert (repo_type, repo) == ("dataset", assets.DEFAULT_REPO)
        # imitate/eval/<platform>/{robot,human/L0}/<entry>.mp4 (the dataset's own names)
        assert file.startswith("imitate/eval/") and file.endswith(".mp4")
        assert file.split("/")[3] == ("human" if entry.demo.source.value == "human" else "robot")


def test_suite_uris_lists_each_demo_once(tmp_path):
    tracks = json.loads((ROOT / "suites/robotwin/v1.0.json").read_text())["tracks"]
    demos = tracks["imitate"] + tracks["imitate_human"]
    uris = assets.suite_uris(ROOT / "suites/robotwin/v1.0.json")
    assert len(uris) == len({e["demo"]["uri"] for e in demos}) == len(demos)


def test_resolve_dir_uses_the_local_mirror(tmp_path, monkeypatch):
    layouts = tmp_path / "bench_assets" / "some" / "set-a"
    layouts.mkdir(parents=True)
    monkeypatch.setenv("XSTEER_ASSETS_DIR", str(tmp_path))
    uri = assets.hf_uri("bench_assets/some/set-a/")
    assert assets.resolve_dir(uri) == layouts
    assert assets.resolve_dir(str(layouts)) == layouts
    with pytest.raises(FileNotFoundError):
        assets.resolve_dir(assets.hf_uri("bench_assets/some/missing"))
