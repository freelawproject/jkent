"""``docker/`` — what the image and compose file may and may not refer to."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

_DOCKER = Path(__file__).parents[2] / "docker"


@pytest.mark.parametrize(
    "name", ["Dockerfile", "compose.yaml", "entrypoint.sh"]
)
def test_no_downstream_project_names(name: str) -> None:
    # Downstream tools bring their own overlay (JKENT_EXTRA_EDITABLES plus
    # mounts); jkent's image knows nothing about them.
    text = (_DOCKER / name).read_text()
    assert not re.search(r"\b(jent|westlean)\b", text, re.IGNORECASE)


def _service() -> dict[str, Any]:
    compose = yaml.safe_load((_DOCKER / "compose.yaml").read_text())
    return compose["services"]["jkent"]


# `${VAR}`, `${VAR:-default}` or `${VAR:?message}`, then the container path.
_VOLUME = re.compile(r"^\$\{(\w+)(?::([-?])([^}]*))?\}:(/[^:]*)(:ro)?$")


def test_no_default_points_outside_the_repo() -> None:
    # A sibling-checkout default bakes one machine's layout into the file; a
    # path outside the repo must come from a required variable instead.
    repo = _DOCKER.parent.resolve()
    for volume in _service()["volumes"]:
        match = _VOLUME.match(volume)
        assert match, volume
        _var, kind, default, _target, _ro = match.groups()
        if kind != "-" or default.startswith("~"):
            continue
        assert (_DOCKER / default).resolve().is_relative_to(repo), volume


def test_stop_waits_for_a_graceful_shutdown() -> None:
    # docker's 10s default SIGKILLs a run still finishing in-flight browser
    # requests, leaving its row RUNNING and the exit code 137, not 130.
    assert _service()["stop_grace_period"] == "2m"


def test_juriscraper_path_is_required() -> None:
    sources = {
        match.group(4): match
        for match in map(_VOLUME.match, _service()["volumes"])
        if match
    }
    juriscraper = sources["/work/juriscraper"]
    assert juriscraper.group(1, 2) == ("JKENT_JURISCRAPER_PATH", "?")
