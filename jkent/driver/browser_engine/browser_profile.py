"""Declarative browser profile for Playwright driver.

A browser profile is a directory containing a ``manifest.json`` and optional
JavaScript init scripts.  It configures how the Playwright driver launches the
browser — enabling persistent contexts and init scripts that run before
page JavaScript.

Security:
    - ``manifest.json`` is parsed with ``json.loads()`` — no code execution.
    - Init scripts run in the browser page context via Playwright's
      ``add_init_script()`` — they cannot access Python or the filesystem.
    - Script paths are resolved and checked against the profile directory,
      and ``name`` must be a single path component, to prevent path
      traversal.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError

logger = logging.getLogger(__name__)

_BrowserType = Literal["chromium", "firefox", "webkit"]
VALID_BROWSER_TYPES = frozenset(get_args(_BrowserType))


class _Manifest(BaseModel):
    """The JSON shape of ``manifest.json``: each field's type, strictly.

    Strict, so a JSON value of the wrong type is rejected rather than
    coerced (``"persistent_context": "false"`` is not ``True``). Unknown
    keys are ignored, as they always were.
    """

    model_config = ConfigDict(strict=True, extra="ignore")

    schema_version: Literal[1]
    name: str = Field(min_length=1)
    description: str = ""
    browser_type: _BrowserType | None = None
    channel: str | None = None
    persistent_context: bool = False
    launch_options: dict[str, Any] = Field(default_factory=dict)
    context_options: dict[str, Any] = Field(default_factory=dict)
    camoufox_options: dict[str, Any] = Field(default_factory=dict)
    init_scripts: list[str] = Field(default_factory=list)
    protocol_params: Any = None


@dataclass(frozen=True)
class BrowserProfile:
    """Immutable browser configuration loaded from a profile directory.

    A profile is a set of defaults: whatever the engine is explicitly given
    (its constructor arguments, a browser a scraper requirement selected)
    wins over the profile's value, which wins over the engine's built-in
    default (see :func:`~jkent.driver.browser_engine.engines.base.layer_options`).

    Attributes:
        profile_dir: Resolved absolute path to the profile directory.
        schema_version: Manifest schema version (must be 1).
        name: Human-readable profile name.
        description: Optional description.
        browser_type: Playwright browser type to use when nothing explicit
            chose one; ``None`` (omitted from the manifest) has no opinion.
        channel: Optional browser channel (e.g. ``"chrome"``).
        persistent_context: If True, use ``launch_persistent_context()``.
        launch_options: Options passed to ``launch()`` or
            ``launch_persistent_context()``.
        context_options: Options passed to ``new_context()`` (non-persistent)
            or merged into ``launch_persistent_context()`` (persistent).
        camoufox_options: Camoufox-specific kwargs (e.g. ``humanize``,
            ``geoip``, ``os``, ``screen``, ``fonts``, ``block_images``,
            ``block_webrtc``).  CamoufoxEngine only.
        init_scripts: Resolved absolute paths to JS files loaded via
            ``context.add_init_script()``.
    """

    profile_dir: Path
    schema_version: int
    name: str
    description: str
    browser_type: str | None
    channel: str | None
    persistent_context: bool
    launch_options: dict[str, Any] = field(default_factory=dict)
    context_options: dict[str, Any] = field(default_factory=dict)
    camoufox_options: dict[str, Any] = field(default_factory=dict)
    init_scripts: list[Path] = field(default_factory=list)


def load_browser_profile(profile_path: Path) -> BrowserProfile:
    """Load and validate a browser profile from a directory.

    Args:
        profile_path: Path to profile directory containing ``manifest.json``.

    Returns:
        Validated :class:`BrowserProfile` instance.

    Raises:
        FileNotFoundError: If the directory or ``manifest.json`` doesn't exist.
        ValueError: If the manifest is invalid or contains path traversal.
    """
    profile_dir = profile_path.resolve()
    if not profile_dir.is_dir():
        raise FileNotFoundError(f"Profile directory not found: {profile_path}")

    manifest_path = profile_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"manifest.json not found in profile directory: {profile_dir}"
        )

    # --- Validate field types ---
    try:
        manifest = _Manifest.model_validate(
            json.loads(manifest_path.read_text(encoding="utf-8"))
        )
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(map(str, error['loc'])) or 'top level'}: "
            f"{error['msg']}"
            for error in exc.errors()
        )
        raise ValueError(f"Invalid {manifest_path}: {problems}") from exc

    name = manifest.name
    # ``name`` is a directory under the run's browser data
    # (``resolve_user_data_dir``), so it must be exactly one component.
    if name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(
            f"manifest.json 'name' must be a single path component: {name!r}"
        )

    if manifest.protocol_params:
        # Rejected rather than ignored: launching without the stealth params
        # the manifest asks for would fail silently.
        raise ValueError(
            "protocol_params is no longer supported; remove it from "
            f"{manifest_path}"
        )

    # --- Resolve init script paths ---
    init_scripts: list[Path] = []
    for rel in manifest.init_scripts:
        init_scripts.append(_validate_script_path(profile_dir, rel))

    return BrowserProfile(
        profile_dir=profile_dir,
        schema_version=manifest.schema_version,
        name=name,
        description=manifest.description,
        browser_type=manifest.browser_type,
        channel=manifest.channel,
        persistent_context=manifest.persistent_context,
        launch_options=manifest.launch_options,
        context_options=manifest.context_options,
        camoufox_options=manifest.camoufox_options,
        init_scripts=init_scripts,
    )


def _validate_script_path(profile_dir: Path, script_rel: str) -> Path:
    """Validate that a script path stays inside the profile directory.

    Args:
        profile_dir: Resolved profile directory.
        script_rel: Relative path from the manifest.

    Returns:
        Resolved absolute path to the script file.

    Raises:
        ValueError: If the path escapes the profile directory.
        FileNotFoundError: If the script file doesn't exist.
    """
    if not isinstance(script_rel, str):
        raise ValueError(
            f"Init script path must be a string, got {type(script_rel)}"
        )

    resolved = (profile_dir / script_rel).resolve()
    if not resolved.is_relative_to(profile_dir):
        raise ValueError(
            f"Init script path escapes profile directory: {script_rel}"
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"Init script not found: {resolved}")

    return resolved
