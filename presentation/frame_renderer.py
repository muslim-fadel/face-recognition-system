"""
presentation/frame_renderer.py

Handles all OpenCV drawing on the camera frame.
Isolated from recognition logic — receives RecognizedFace results
and annotates the frame with bounding boxes and labels.

Color coding:
  - YELLOW → detected face (no identity match)
  - BLUE   → known person (recognized)
  - RED    → WANTED person (triggers audio alert separately)

Visual alert:
  When a wanted person is on screen, a flashing red border and
  "⚠ WANTED" banner are rendered for maximum visibility.
"""

import time
import cv2
import numpy as np
from typing import List

from domain.entities.face import RecognizedFace


# BGR color palette
COLOR_UNKNOWN  = (0, 255, 255)   # Yellow — detected but unrecognized
COLOR_KNOWN    = (255, 100, 0)   # Blue   — recognized identity
COLOR_WANTED   = (0, 0, 255)     # Red    — wanted person

FONT           = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE     = 0.75
FONT_THICKNESS = 2
BOX_THICKNESS  = 2


class FrameRenderer:
    """
    Draws recognition overlays on BGR frames.
    Stateless — safe to call from any thread.
    """

    def render(self, frame: np.ndarray, results: List[RecognizedFace]) -> np.ndarray:
        """
        Annotates frame in-place with bounding boxes and identity labels.
        Returns the same frame for convenient chaining.
        """
        has_wanted = False

        for face in results:
            color = self._pick_color(face)
            self._draw_box(frame, face, color)
            self._draw_label(frame, face, color)
            if face.is_wanted:
                has_wanted = True

        self._draw_hud(frame, results)

        # ── Visual alert: flashing red border when wanted person is on screen ──
        if has_wanted:
            self._draw_wanted_alert(frame)

        return frame

    # ------------------------------------------------------------------
    # Private drawing helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _pick_color(face: RecognizedFace) -> tuple:
        if face.is_wanted:
            return COLOR_WANTED
        if face.is_known:
            return COLOR_KNOWN
        return COLOR_UNKNOWN

    @staticmethod
    def _draw_box(frame: np.ndarray, face: RecognizedFace, color: tuple) -> None:
        b = face.bbox
        thickness = BOX_THICKNESS
        if face.is_wanted:
            thickness = 4  # thicker border for wanted persons
        cv2.rectangle(frame, (b.x1, b.y1), (b.x2, b.y2), color, thickness)

    @staticmethod
    def _draw_label(frame: np.ndarray, face: RecognizedFace, color: tuple) -> None:
        b = face.bbox
        if face.is_wanted:
            tag = f"WANTED: {face.identity}"
        elif face.is_known:
            tag = face.identity
        else:
            tag = "Unknown"

        label = f"{tag}  ({face.similarity:.2f})" if face.is_known else "Unknown"

        # Background pill for readability
        (w, h), _ = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
        cv2.rectangle(
            frame,
            (b.x1, b.y1 - h - 12),
            (b.x1 + w + 6, b.y1),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            label,
            (b.x1 + 3, b.y1 - 6),
            FONT,
            FONT_SCALE,
            (255, 255, 255),   # white text on colored background
            FONT_THICKNESS,
        )

    @staticmethod
    def _draw_hud(frame: np.ndarray, results: List[RecognizedFace]) -> None:
        """
        Top-left HUD showing total faces detected and how many are known.
        """
        total   = len(results)
        known   = sum(1 for f in results if f.is_known)
        wanted  = sum(1 for f in results if f.is_wanted)

        lines = [
            f"Faces : {total}",
            f"Known : {known}",
        ]
        if wanted:
            lines.append(f"WANTED: {wanted}")

        for i, line in enumerate(lines):
            color = COLOR_WANTED if (i == 2 and wanted) else (200, 200, 200)
            cv2.putText(frame, line, (10, 28 + i * 28), FONT, 0.65, color, 2)

    @staticmethod
    def _draw_wanted_alert(frame: np.ndarray) -> None:
        """
        Draws a flashing red border and a large WANTED banner at the top
        of the frame.  The flash is driven by the current clock so it
        pulses ~2 Hz regardless of FPS.
        """
        h, w = frame.shape[:2]

        # Flashing border: visible for 250 ms, hidden for 250 ms
        flash_on = int(time.time() * 4) % 2 == 0
        if flash_on:
            # Red border around entire frame
            border = 6
            cv2.rectangle(frame, (0, 0), (w - 1, h - 1), COLOR_WANTED, border)

        # Persistent banner at top
        banner_h = 44
        overlay = frame[:banner_h, :].copy()
        cv2.rectangle(frame, (0, 0), (w, banner_h), COLOR_WANTED, cv2.FILLED)

        # Semi-transparent blend
        alpha = 0.7
        frame[:banner_h, :] = cv2.addWeighted(
            frame[:banner_h, :], alpha, overlay, 1 - alpha, 0
        )

        # Banner text
        text = "!! WANTED PERSON DETECTED !!"
        (tw, th), _ = cv2.getTextSize(text, FONT, 1.0, 2)
        tx = (w - tw) // 2
        ty = (banner_h + th) // 2
        cv2.putText(frame, text, (tx, ty), FONT, 1.0, (255, 255, 255), 2)
