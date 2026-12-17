"""The memory shell sandbox (xsteer/agents/memory_shell.sh) needs Linux with setpriv, capsh and
chroot; tests that start it are skipped elsewhere."""

import shutil
from pathlib import Path

import pytest

SANDBOX = bool(shutil.which("setpriv")) and Path("/usr/sbin/capsh").exists()
NEEDS_SANDBOX = {
    "test_scoped_shell_bootstrap_with_cli_path",
    "test_scoped_shell_reports_truncation_and_permits_lossless_paging",
    "test_real_shell_scopes",
    "test_paired_concurrent",
    "test_normal_runner_routing",
}


def pytest_collection_modifyitems(config, items):
    if SANDBOX:
        return
    skip = pytest.mark.skip(reason="needs Linux setpriv/capsh for the memory sandbox")
    for item in items:
        if item.originalname in NEEDS_SANDBOX or item.name in NEEDS_SANDBOX:
            item.add_marker(skip)
