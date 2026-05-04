"""
presentation/recognition_worker.py

Background thread that continuously pulls frames from a shared
frame buffer, runs the full recognition pipeline (detect → recognize
→ alert → log), and writes results back to a shared result buffer.

This is the only place that coordinates use cases together.
The camera loop (main.py) feeds frames in and reads results out.
"""

import time
import threading
import logging
from typing import List, Optional

import numpy as np

from domain.entities.face import RecognizedFace
from application.use_cases.recognize_face import RecognizeFaceUseCase
from application.use_cases.log_face import LogFaceUseCase
from application.use_cases.alert_wanted import AlertWantedUseCase

logger = logging.getLogger(__name__)


class RecognitionWorker:
    """
    Runs the recognition pipeline in a dedicated background thread.

    Frame → DetectFaces → RecognizeFace (per face) → AlertWanted → LogFace
                                                     ↓
                                               latest_results (read by UI)

    Args:
        vision_adapter:      Provides detect(frame) → List[DetectedFace]
        recognize_use_case:  Resolves identity of each DetectedFace
        log_use_case:        Persists recognized events to DB
        alert_use_case:      Triggers audio alerts for wanted persons
        process_every_n:     Throttle: run recognition every N calls to
                             process(), skipping intermediate frames.
        sleep_ms:            Sleep between recognition cycles (ms).
    """

    def __init__(
        self,
        vision_adapter,
        recognize_use_case: RecognizeFaceUseCase,
        log_use_case: LogFaceUseCase,
        alert_use_case: AlertWantedUseCase,
        process_every_n: int = 3,
        sleep_ms: int = 33,
    ):
        self._vision = vision_adapter
        self._recognize = recognize_use_case
        self._log = log_use_case
        self._alert = alert_use_case
        self._process_every_n = process_every_n
        self._sleep_sec = sleep_ms / 1000.0

        # Shared state between worker thread and camera loop
        self._frame_lock = threading.Lock()
        self._current_frame: Optional[np.ndarray] = None
        self._latest_results: List[RecognizedFace] = []
        self._running = False
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Starts the background recognition thread."""
        self._running = True
        self._thread = threading.Thread(
            target=self._recognition_loop, daemon=True, name="RecognitionWorker"
        )
        self._thread.start()
        logger.info("RecognitionWorker thread started.")

    def stop(self) -> None:
        """Signals the background thread to stop and waits for it."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=3.0)
        logger.info("RecognitionWorker thread stopped.")

    # ------------------------------------------------------------------
    # Thread-safe interface used by the camera loop
    # ------------------------------------------------------------------

    def submit_frame(self, frame: np.ndarray) -> None:
        """
        Camera loop calls this every frame.
        Replaces the current pending frame (we only care about the latest).
        """
        with self._frame_lock:
            self._current_frame = frame

    @property
    def latest_results(self) -> List[RecognizedFace]:
        """Returns the most recent recognition results (thread-safe read)."""
        return self._latest_results

    # ------------------------------------------------------------------
    # Worker loop (runs in background thread)
    # ------------------------------------------------------------------

    def _recognition_loop(self) -> None:
        logger.info("Recognition loop running.")

        while self._running:
            frame = self._grab_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            results = self._process_frame(frame)
            self._latest_results = results  # atomic assignment is GIL-safe

            time.sleep(self._sleep_sec * self._process_every_n)

    def _grab_frame(self) -> Optional[np.ndarray]:
        """Thread-safe frame grab — returns a copy to avoid tearing."""
        with self._frame_lock:
            if self._current_frame is None:
                return None
            return self._current_frame.copy()

    def _process_frame(self, frame: np.ndarray) -> List[RecognizedFace]:
        """
        Full pipeline for one frame:
          detect → recognize → alert → log
        Returns list of RecognizedFace results.
        """
        detected_faces = self._vision.detect(frame)
        results: List[RecognizedFace] = []

        if detected_faces:
            logger.debug(
                "[PIPELINE] Frame has %d detected face(s).", len(detected_faces)
            )

        for detected in detected_faces:
            # 1. Resolve identity
            recognized = self._recognize.execute(detected)

            logger.debug(
                "[PIPELINE] Recognized: '%s'  similarity=%.4f  is_known=%s",
                recognized.identity, recognized.similarity, recognized.is_known,
            )

            # 2. Check wanted list (mutates recognized.is_wanted if matched)
            self._alert.execute(recognized)

            if recognized.is_wanted:
                logger.warning(
                    "🚨 [PIPELINE] WANTED person on screen: '%s' (sim=%.4f)",
                    recognized.identity, recognized.similarity,
                )

            # 3. Persist to database (respects cooldown internally)
            self._log.execute(recognized)

            results.append(recognized)

        return results
