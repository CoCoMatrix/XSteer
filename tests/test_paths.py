import pytest

from xsteer.paths import data_dir, run_dir


def test_paths_follow_env_vars(monkeypatch, tmp_path):
    monkeypatch.setenv("XSTEER_DATA", str(tmp_path / "data"))
    monkeypatch.setenv("XSTEER_OUTPUT", str(tmp_path / "out"))
    assert data_dir("robodojo", "annotations") == tmp_path / "data" / "robodojo" / "annotations"
    assert run_dir("r1") == tmp_path / "out" / "runs" / "r1"


def test_missing_env_var_is_a_clear_error(monkeypatch):
    monkeypatch.delenv("XSTEER_DATA", raising=False)
    with pytest.raises(RuntimeError, match="XSTEER_DATA"):
        data_dir("robodojo", "raw")
