"""The Imitate tracks reuse the Instruct track, instruction included, and add a demo."""

from pathlib import Path

from xsteer.schema.suite import Split, Track, load_suite

SUITES = Path(__file__).resolve().parents[1] / "suites" / "libero"
RELEASE = SUITES / "v1.0.json"
SPLITS = {
    "spatial": Split.IMITATE_TARGET,
    "rebind": Split.IMITATE_TARGET,
    "motion": Split.IMITATE_MANNER,
    "composition": Split.IMITATE_SEQUENCE,
}


def dataset_name(entry_id: str) -> str:
    """The Hugging Face dataset still names LIBERO videos by their earlier ids (libero-plus-*)."""
    return (
        "libero-plus-" + entry_id[len("libero-") :] if entry_id.startswith("libero-") else entry_id
    )


def test_imitate_mirrors_instruct():
    imitate = load_suite(RELEASE, "imitate")
    instruct = {e.entry_id: e for e in load_suite(RELEASE, "instruct").entries}
    assert imitate.platform == "libero" and imitate.entries
    for e in imitate.entries:
        src = instruct[e.entry_id]
        assert e.track is Track.IMITATE and e.split is SPLITS[src.split.value]
        assert e.instruction == src.instruction
        assert e.notes == src.notes
        assert e.demo is not None and e.demo.uri.endswith(f"/{dataset_name(e.entry_id)}.mp4")


def test_imitate_covers_every_platform_with_robot_and_human_demos():
    root = SUITES.parent
    for platform in ("libero", "robocasa365", "robocasa_gr1", "robodojo", "robotwin"):
        robot = load_suite(root / platform / "v1.0.json", "imitate")
        human = load_suite(root / platform / "v1.0.json", "imitate_human")
        assert {e.demo.source.value for e in robot.entries} == {"self"}
        assert {e.demo.source.value for e in human.entries} == {"human"}
        # The human video is made from the robot one: same entries (minus a missing video), same
        # recording seed and the Instruct instruction.
        by_id = {e.entry_id: e for e in robot.entries}
        assert {e.entry_id for e in human.entries} <= set(by_id)
        for e in human.entries:
            assert e.demo.source_seed == by_id[e.entry_id].demo.source_seed
            assert e.instruction == by_id[e.entry_id].instruction


def test_imitate_demos_are_never_recorded_on_an_evaluation_seed():
    for path in SUITES.parent.glob("*/v1.0.json"):
        for track in ("imitate", "imitate_human"):
            for e in load_suite(path, track).entries:
                assert e.demo.source_seed is None or e.demo.source_seed not in e.seeds, e.entry_id
