"""Per-browser Xvfb displays, so OS-level input can target one browser.

``CloudflareHandler`` clears a challenge by posting a real X11 pointer event
(``xdotool``), the only input Turnstile accepts.
X has **one pointer per display** and, with no window manager under Xvfb, every
window is placed at 0,0 — so windows sharing a display overlap exactly and only
the topmost receives pointer input.

This module gives each **browser** its own display, which isolates browsers from
each other and from anything else on the host's display (the container's shared
``:99``, other tooling, a second engine in the same process).

⚠️ **It does not make concurrent workers safe on its own.** The transport runs a
single browser and leases each worker its own page, and every Playwright page is
a separate OS window inside that one browser — 3 pages produce 3 X windows, all
at 0,0 and all the same size. Those windows share this display, so
``CloudflareHandler`` still has to ``bring_to_front()`` the page it means to
click and hold a lock across raise → locate → click. Per-display isolation is
about browsers; ``bring_to_front`` + the lock is about pages.

Why not camoufox's own ``headless="virtual"``:

* It spawns Xvfb with ``-screen 0 1x1x24``. On a 1x1 screen the pointer is
  clamped to 0,0 — ``xdotool mousemove 400 300`` then reports ``x:0 y:0`` — so
  no click can be placed.
* It kills the display from ``browser.close``, which breaks
  :meth:`CamoufoxEngine.restart_context`: a rolling restart closes the browser,
  the display dies with it, and the replacement has nowhere to map a window.
* Passing ``virtual_display=`` mutates ``os.environ["DISPLAY"]`` in this process
  (camoufox does ``env = environ`` then assigns into it), so with several
  browsers the last launch wins and nothing can tell which display is whose.

Hence: we own the Xvfb lifecycle, pass ``env=`` explicitly, and keep the
display→browser mapping in :data:`_displays` rather than in the environment.
"""

from __future__ import annotations

import logging
import os
import select
import subprocess
import sys
import time
from shutil import which
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

if TYPE_CHECKING:
    from playwright.async_api import BrowserContext

logger = logging.getLogger(__name__)

# Matches the container's screen. Large enough for camoufox's randomised window
# sizes (~1500x900 observed) with room to spare, and an unremarkable resolution
# — the display's dimensions are visible to the page as ``screen.width/height``.
DEFAULT_GEOMETRY = "1920x1080x24"

# How long Xvfb gets to bind a display and report it ready.
_START_TIMEOUT_S = 10.0

# Which display each browser context is on. Keyed weakly so a closed context
# does not pin its entry, and deliberately *not* stored in ``os.environ``:
# workers are asyncio tasks in one process, so the environment cannot describe
# more than one browser.
_displays: WeakKeyDictionary[BrowserContext, str] = WeakKeyDictionary()


def register(context: BrowserContext, display: str) -> None:
    """Record that ``context``'s browser is on ``display``."""
    _displays[context] = display


def display_for(context: BrowserContext | None) -> str | None:
    """The display ``context``'s browser is on, or ``None`` if unknown.

    ``None`` means "no private display was allocated for this browser" — the
    caller should fall back to ``$DISPLAY`` *and* to serialising its input,
    because on a shared display it cannot know its clicks are unambiguous.

    Args:
        context: The browser context to look up, or ``None``.

    Returns:
        The display name, or ``None`` if none was registered.
    """
    if context is None:
        return None
    return _displays.get(context)


def supported() -> bool:
    """Whether a private display can be allocated here.

    Returns:
        Whether this is a Linux host with Xvfb on ``PATH``.
    """
    return sys.platform.startswith("linux") and which("Xvfb") is not None


class XvfbDisplay:
    """One Xvfb process, owned by whoever started it.

    Lifetime is deliberately **wider than the browser's**: the engine starts
    this in ``acquire()`` and stops it when the context manager exits, so a
    rolling browser restart in between re-maps its window onto the same
    still-running display.
    """

    def __init__(self, geometry: str = DEFAULT_GEOMETRY) -> None:
        """Describe a display without starting it.

        Args:
            geometry: Xvfb ``-screen`` geometry, e.g. ``1920x1080x24``.
        """
        self._geometry = geometry
        self._proc: subprocess.Popen[bytes] | None = None
        self._display: str | None = None

    @property
    def display(self) -> str | None:
        """The display name once started, else ``None``."""
        return self._display

    def start(self) -> str:
        """Spawn Xvfb on a free display number and return it (e.g. ``":137"``).

        Blocking: spawns a process and waits for the server to accept
        connections. Call it off the event loop (``asyncio.to_thread``).

        Xvfb picks the number itself (``-displayfd``): it binds the first
        free one and writes it back once it is ready for clients. Binding is
        what reserves a number, so two servers starting at once cannot end
        up on the same display, as they could if we chose a number first.

        One display per ``XvfbDisplay`` is all that is supported for now: a
        second ``start()`` before :meth:`stop` raises.

        Returns:
            The display name, e.g. ``":137"``.

        Raises:
            RuntimeError: if this display is already started, Xvfb is
                unavailable, or the server exits or stays silent for
                ``_START_TIMEOUT_S`` without reporting a display.
        """
        if self._proc is not None:
            raise RuntimeError(
                f"XvfbDisplay already started on {self._display}; stop() it "
                "first"
            )
        if not supported():
            raise RuntimeError(
                "Xvfb is unavailable (needs Linux + Xvfb on PATH)"
            )
        read_fd, write_fd = os.pipe()
        try:
            try:
                proc = subprocess.Popen(  # fixed argv, no shell
                    [
                        "Xvfb",
                        "-displayfd",
                        str(write_fd),
                        "-screen",
                        "0",
                        self._geometry,
                        "-nolisten",
                        "tcp",
                    ],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    pass_fds=(write_fd,),
                )
            finally:
                # Only the child's copy stays open, so end-of-file on the
                # read side means the server exited.
                os.close(write_fd)
            try:
                display = _read_display(read_fd, _START_TIMEOUT_S)
            except BaseException:
                _kill(proc)
                raise
        finally:
            os.close(read_fd)
        if display is None:
            _kill(proc)
            raise RuntimeError(
                "Xvfb did not report a display within "
                f"{_START_TIMEOUT_S}s (exit status {proc.returncode})"
            )
        self._proc = proc
        self._display = display
        logger.info(
            "Allocated virtual display %s (%s) for a camoufox browser",
            display,
            self._geometry,
        )
        return display

    def stop(self) -> None:
        """Terminate the server. Safe to call twice, and never raises."""
        proc, display = self._proc, self._display
        self._proc = None
        self._display = None
        if proc is None:
            return
        try:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        except Exception:  # teardown must not mask a real error
            logger.debug("Xvfb %s teardown failed", display, exc_info=True)
        else:
            logger.debug("Stopped virtual display %s", display)


def _read_display(fd: int, timeout_s: float) -> str | None:
    """The display Xvfb writes to its ``-displayfd`` pipe, once it is ready.

    Args:
        fd: The read end of the pipe.
        timeout_s: How long to wait for the full line.

    Returns:
        The display name, e.g. ``":137"``, or ``None`` if the server closed
        the pipe (it exited) or did not finish the line in time.
    """
    deadline = time.monotonic() + timeout_s
    line = b""
    while not line.endswith(b"\n"):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        readable, _, _ = select.select([fd], (), (), remaining)
        if not readable:
            return None
        chunk = os.read(fd, 16)
        if not chunk:
            return None
        line += chunk
    return f":{int(line)}"


def _kill(proc: subprocess.Popen[bytes]) -> None:
    """Kill a server that never became ready and reap it."""
    proc.kill()
    proc.wait(timeout=5)


def env_for(display: str) -> dict[str, str]:
    """A child environment pointed at ``display``.

    A copy — never a mutated ``os.environ``, which would redirect every later
    launch in this process and is the bug camoufox's ``virtual_display`` has.

    Args:
        display: The display name children should use.

    Returns:
        A copy of ``os.environ`` with ``DISPLAY`` overridden.
    """
    return {**os.environ, "DISPLAY": display}
