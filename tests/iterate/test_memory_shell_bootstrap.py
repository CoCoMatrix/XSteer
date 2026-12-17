"""Regression for the formal MCP server's scrubbed PATH."""

import tempfile
from pathlib import Path

from xsteer.agents.memory_tools import prepare_scratch, scoped_shell


def test_scoped_shell_bootstrap_with_cli_path(monkeypatch):
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin:/bin")
    with tempfile.TemporaryDirectory() as root:
        base = Path(root)
        public = base / "public"
        public.mkdir()
        (public / "README.md").write_text("only-visible-input")
        private = base / "private-controller-note"
        private.write_text("outside")
        scratch = base / "scratch"
        prepare_scratch(public, scratch)
        cmd = f"test ! -e '{private}' && test ! -w README.md && cat README.md"
        assert scoped_shell(public, scratch, cmd) == (0, "only-visible-input")


def test_scoped_shell_reports_truncation_and_permits_lossless_paging(tmp_path):
    public = tmp_path / "projection"
    history = public / "history"
    history.mkdir(parents=True)
    (public / "README.md").touch()
    original = [f"action-{i} " + "x" * 140 for i in range(90)]
    (history / "actions.jsonl").write_text("\n".join(original) + "\n")
    scratch = tmp_path / "scratch"
    prepare_scratch(public, scratch)
    code, long = scoped_shell(public, scratch, "cat history/actions.jsonl")
    assert code == 0
    assert "[truncated " in long and "read a smaller range" in long
    recovered = []
    for first in range(1, 91, 20):
        code, part = scoped_shell(
            public, scratch, f"sed -n '{first},{first + 19}p' history/actions.jsonl"
        )
        assert code == 0 and "[truncated" not in part
        recovered.extend(part.splitlines())
    assert recovered == original
