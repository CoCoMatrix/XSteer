"""Every suite file in the repo must parse and pass validation (replaces a CI script)."""

import json
from pathlib import Path

import pytest

from xsteer.schema import RELEASE, RELEASE_TRACKS, load_release, load_suite
from xsteer.schema.suite import Track

ROOT = Path(__file__).resolve().parents[1] / "suites"
SUITES = sorted(ROOT.rglob("*.json"))
RELEASES = sorted(ROOT.glob(f"*/{RELEASE}.json"))
TRACK_OF = {
    "instruct": Track.INSTRUCT,
    "standard": Track.INSTRUCT,
    "imitate": Track.IMITATE,
    "imitate_human": Track.IMITATE,
}


@pytest.mark.parametrize("path", SUITES, ids=lambda p: str(p.relative_to(p.parents[1])))
def test_suite_is_valid(path):
    if "tracks" in json.loads(path.read_text()):
        load_release(path)
    else:
        load_suite(path)


@pytest.mark.parametrize("path", RELEASES, ids=lambda p: p.parent.name)
def test_release_tracks(path):
    release = load_release(path)
    assert release.platform == path.parent.name and release.release == RELEASE
    assert list(release.tracks) == [t for t in RELEASE_TRACKS if t in release.tracks]
    assert {"instruct", "standard", "imitate", "imitate_human"} <= set(release.tracks)
    for name, entries in release.tracks.items():
        if name in TRACK_OF:
            assert {e.track for e in entries} == {TRACK_OF[name]}, name
        assert load_suite(f"{path}#{name}").suite_version == release.suite_version(name)
