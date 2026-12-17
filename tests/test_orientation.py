import numpy as np
import pytest

from xsteer.agents import orientation as O


def random_rotations(n, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q = rng.normal(size=4)
        out.append(O.quat_to_matrix(*q))
    return out


@pytest.mark.parametrize("fmt", O.FORMATS)
def test_formats_round_trip(fmt):
    for m in random_rotations(50) + [O.from_axes([0, 0, -1], [1, 0, 0])]:
        back = O.parse(O.render(m, fmt), fmt)
        assert O.angle_error(back, m, symmetric=False) < 0.2


def test_pointing_down_is_the_euler_gimbal_lock():
    down = O.from_axes([0, 0, -1], [0, 1, 0])
    fields = O.render(down, "E")
    assert fields["pitch"] == 90.0
    assert O.angle_error(O.parse(fields, "E"), down, symmetric=False) < 0.2


def test_symmetric_error_accepts_the_flipped_closing_direction():
    m = O.from_axes([0, 0, -1], [1, 0, 0])
    flipped = O.from_axes([0, 0, -1], [-1, 0, 0])
    assert O.angle_error(flipped, m) == pytest.approx(0, abs=1e-6)
    assert O.angle_error(flipped, m, symmetric=False) == pytest.approx(180, abs=1e-4)


def test_parse_rejects_bad_fields():
    with pytest.raises(ValueError):
        O.parse({"roll": 1, "pitch": 2}, "E")
    with pytest.raises(ValueError):
        O.parse({"approach": [0, 0, 1], "closing": [0, 0, 2]}, "A")
    with pytest.raises(ValueError):
        O.parse({"qw": 0, "qx": 0, "qy": 0, "qz": 0}, "Q")


def test_extract_json_takes_the_last_object():
    text = 'Thinking {"a": 1} ... final: {"approach": [0, 0, -1], "closing": [1, 0, 0]}'
    assert O.extract_json(text) == {"approach": [0, 0, -1], "closing": [1, 0, 0]}
    with pytest.raises(ValueError):
        O.extract_json("no json here")
