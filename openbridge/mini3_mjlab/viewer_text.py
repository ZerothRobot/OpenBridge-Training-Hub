"""Latest-only HUD updates without waiting for rendering on the physics thread."""

from __future__ import annotations

import logging
import math
from threading import Condition, Thread
import time
from typing import Protocol


TextOverlay = tuple[int, int, str, str]
_LOGGER = logging.getLogger(__name__)


class TextViewer(Protocol):
    def is_running(self) -> bool: ...

    def set_texts(self, texts: TextOverlay) -> None: ...


class ViewerTextUpdater:
    """Publish the latest overlay asynchronously. Close the viewer before the worker."""

    def __init__(self, viewer: TextViewer, refresh_hz: float = 10.0) -> None:
        if not math.isfinite(refresh_hz) or refresh_hz <= 0:
            raise ValueError("HUD refresh rate must be finite and positive")
        self._viewer = viewer
        self._period = 1.0 / refresh_hz
        self._condition = Condition()
        self._pending: TextOverlay | None = None
        self._closed = False
        self._thread = Thread(target=self._run, name="mini3-viewer-hud", daemon=True)
        self._thread.start()

    def publish(self, texts: TextOverlay) -> None:
        """Replace the pending immutable overlay without calling the viewer."""
        with self._condition:
            if not self._closed:
                self._pending = texts
                self._condition.notify()

    def close(self) -> None:
        """Discard queued text and bound shutdown even if rendering is stuck."""
        with self._condition:
            self._closed = True
            self._pending = None
            self._condition.notify()
        self._thread.join(timeout=0.25)

    def _run(self) -> None:
        next_update = 0.0
        try:
            while True:
                with self._condition:
                    while True:
                        if self._closed:
                            return
                        remaining = next_update - time.monotonic()
                        if self._pending is not None and remaining <= 0:
                            texts, self._pending = self._pending, None
                            break
                        self._condition.wait(
                            timeout=max(remaining, 0) if self._pending is not None else None,
                        )
                if not self._viewer.is_running():
                    return
                self._viewer.set_texts(texts)
                next_update = time.monotonic() + self._period
        except Exception as error:
            # The window may close between is_running() and set_texts(). HUD
            # failure must not stop physics or raise an unhandled thread error.
            with self._condition:
                closed = self._closed
            if not closed:
                _LOGGER.warning("Viewer text updates disabled: %s", error)
        finally:
            with self._condition:
                self._closed = True
                self._pending = None
                self._condition.notify()
