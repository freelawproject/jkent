"""``docker/entrypoint.sh`` — its shell logic, run on the host with stubs.

``xdpyinfo`` is stubbed to report a display (so no Xvfb is started) and
``uv`` to record its argv or fail; nothing here needs docker. The ``/work``
mounts do not exist on the host, so only ``JKENT_EXTRA_EDITABLES`` reaches
the install.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_ENTRYPOINT = Path(__file__).parents[2] / "docker" / "entrypoint.sh"

pytestmark = pytest.mark.skipif(
    shutil.which("bash") is None, reason="needs bash"
)


def _stub(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(0o755)


def _run(
    tmp_path: Path, uv_body: str, extra_editables: str
) -> subprocess.CompletedProcess[str]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _stub(bin_dir, "xdpyinfo", "exit 0")
    _stub(bin_dir, "uv", uv_body)
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "JKENT_EXTRA_EDITABLES": extra_editables,
    }
    return subprocess.run(
        ["bash", str(_ENTRYPOINT), "true"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_extra_editables_join_the_install(tmp_path: Path) -> None:
    # The overlay extension point: each whitespace-separated entry becomes an
    # `-e`, extras included and not glob-expanded.
    argv = tmp_path / "uv-argv"
    result = _run(
        tmp_path,
        f'printf "%s\\n" "$@" > {argv}',
        "/work/one  /work/two[extra]",
    )
    assert result.returncode == 0, result.stderr
    args = argv.read_text().splitlines()
    assert args[-4:] == ["-e", "/work/one", "-e", "/work/two[extra]"]


def test_install_failure_shows_uv_error_and_likely_causes(
    tmp_path: Path,
) -> None:
    result = _run(
        tmp_path,
        'echo "error: uv says the resolve failed" >&2; exit 2',
        "/work/one",
    )
    assert result.returncode == 1
    # uv's own error reaches the operator, not just the entrypoint's.
    assert "error: uv says the resolve failed" in result.stderr
    message = result.stderr.lower()
    # Not just a camoufox conflict: the install resolves on every start, so
    # no network fails it too, and a rebuild would not help with that.
    assert "network" in message
    assert "camoufox" in message
    assert "rebuild" in message
