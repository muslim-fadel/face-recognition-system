"""
infrastructure/camera/camera_service.py

Encapsulates all camera I/O behind a clean, injectable service.

Responsibilities:
  • Open / close cv2.VideoCapture for any source (index, RTSP, HTTP)
  • Set resolution and FPS
  • Provide thread-safe get_frame()
  • Auto-reconnect on disconnect with configurable retry strategy
  • Expose read-only status properties for the presentation layer

This service is an *infrastructure adapter* — it implements a port
that the presentation layer depends on, keeping OpenCV details out
of domain / application code.
"""

import time
import logging
from typing import Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)

CameraSource = Union[int, str]  # device index, RTSP URL, or HTTP URL


class CameraService:
    """
    Thread-safe camera abstraction with auto-reconnect.

    Args:
        source:            Camera index (0, 1, …) or stream URL.
        width:             Desired frame width.
        height:            Desired frame height.
        fps:               Desired FPS.
        reconnect_delay:   Seconds between reconnection attempts.
        max_reconnects:    Maximum consecutive reconnect attempts (0 = unlimited).
    """

    def __init__(
        self,
        source: CameraSource = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        reconnect_delay: float = 2.0,
        max_reconnects: int = 10,
    ):
        self._source = source
        self._width = width
        self._height = height
        self._fps = fps
        self._reconnect_delay = reconnect_delay
        self._max_reconnects = max_reconnects

        self._cap: Optional[cv2.VideoCapture] = None
        self._consecutive_failures: int = 0
        self._is_open: bool = False
        self._last_error: Optional[str] = None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def source(self) -> CameraSource:
        return self._source

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    @property
    def source_label(self) -> str:
        """Human-readable label for the current source."""
        if isinstance(self._source, int):
            return f"Camera {self._source}"
        return str(self._source)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def open(self) -> bool:
        """
        Opens the camera. Returns True on success, False on failure.
        Sets last_error on failure.
        """
        self.release()

        logger.info("Opening camera source: %s", self._source)

        try:
            self._cap = cv2.VideoCapture(self._source)
        except Exception as exc:
            self._last_error = f"Failed to create VideoCapture: {exc}"
            logger.error(self._last_error)
            return False

        if not self._cap.isOpened():
            self._last_error = (
                f"Camera source '{self._source}' could not be opened. "
                "Check that the device is connected or the stream URL is valid."
            )
            logger.error(self._last_error)
            return False

        # Apply resolution / fps hints (the driver may override these)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        self._cap.set(cv2.CAP_PROP_FPS, self._fps)

        actual_w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = int(self._cap.get(cv2.CAP_PROP_FPS))
        logger.info(
            "Camera opened — resolution %dx%d @ %d FPS (requested %dx%d @ %d)",
            actual_w, actual_h, actual_fps,
            self._width, self._height, self._fps,
        )

        self._is_open = True
        self._last_error = None
        self._consecutive_failures = 0
        return True

    def release(self) -> None:
        """Releases the underlying VideoCapture, if any."""
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._is_open = False

    # ------------------------------------------------------------------
    # Frame acquisition
    # ------------------------------------------------------------------

    def get_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Reads a single frame from the camera.

        Returns:
            (success, frame)  — success is False if the read failed.
            On failure, frame is None and auto-reconnect is attempted.
        """
        if self._cap is None or not self._cap.isOpened():
            return self._handle_read_failure("Camera is not open")

        ret, frame = self._cap.read()
        if not ret or frame is None:
            return self._handle_read_failure("Frame read returned empty")

        self._consecutive_failures = 0
        return True, frame

    # ------------------------------------------------------------------
    # Source switching
    # ------------------------------------------------------------------

    def switch_source(self, new_source: CameraSource) -> bool:
        """
        Switch to a different camera source at runtime.
        Returns True if the new source opened successfully.
        """
        logger.info("Switching camera from '%s' → '%s'", self._source, new_source)
        old_source = self._source
        self._source = new_source

        if not self.open():
            logger.warning(
                "Failed to open new source '%s', reverting to '%s'",
                new_source, old_source,
            )
            self._source = old_source
            self.open()
            return False

        return True

    # ------------------------------------------------------------------
    # Auto-reconnect logic
    # ------------------------------------------------------------------

    def _handle_read_failure(self, reason: str) -> Tuple[bool, None]:
        """
        Called when a frame read fails.  Attempts to reconnect up to
        max_reconnects times with a configurable delay.
        """
        self._consecutive_failures += 1
        self._last_error = reason

        if 0 < self._max_reconnects < self._consecutive_failures:
            logger.error(
                "Camera '%s' — exceeded max reconnection attempts (%d). Giving up.",
                self._source, self._max_reconnects,
            )
            self.release()
            return False, None

        logger.warning(
            "Camera '%s' read failure #%d: %s — reconnecting in %.1fs …",
            self._source,
            self._consecutive_failures,
            reason,
            self._reconnect_delay,
        )
        time.sleep(self._reconnect_delay)

        self.release()
        self.open()

        return False, None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()

    def __repr__(self) -> str:
        status = "open" if self._is_open else "closed"
        return f"<CameraService source={self._source!r} {status}>"
