"""
main.py  —  Composition Root & Camera Loop

This is the ONLY file that knows about all layers.
It wires together (injects) every dependency and starts the system.

Boot sequence:
  1. Load config
  2. Build infrastructure adapters (InsightFace, SQLite, audio, camera)
  3. Load known persons
  4. Build use cases (injecting infrastructure)
  5. Build worker + renderer (injecting use cases)
  6. Start worker thread
  7. Run camera loop (presentation layer)
  8. Graceful shutdown on ESC

Controls:
  ESC  → quit
  C    → cycle to next camera source (if CAMERA_SOURCES is configured)
"""

import sys
import logging
import cv2

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ---------------------------------------------------------------------------
# Config (single source of truth)
# ---------------------------------------------------------------------------
import config

# Enable DEBUG-level logging when DEBUG_MODE is on
if getattr(config, "DEBUG_MODE", False):
    logging.getLogger().setLevel(logging.DEBUG)
    logger.info("DEBUG_MODE is ON — verbose recognition logging enabled.")

# ---------------------------------------------------------------------------
# Infrastructure layer
# ---------------------------------------------------------------------------
from infrastructure.vision.insightface_adapter import InsightFaceAdapter, KnownPersonLoader
from infrastructure.database.sqlite_logger import SQLiteFaceLogger
from infrastructure.audio.alert_player import build_alert_player
from infrastructure.camera.camera_service import CameraService

# ---------------------------------------------------------------------------
# Application layer
# ---------------------------------------------------------------------------
from application.use_cases.recognize_face import RecognizeFaceUseCase, FaceMemoryCache
from application.use_cases.log_face import LogFaceUseCase
from application.use_cases.alert_wanted import AlertWantedUseCase

# ---------------------------------------------------------------------------
# Presentation layer
# ---------------------------------------------------------------------------
from presentation.recognition_worker import RecognitionWorker
from presentation.frame_renderer import FrameRenderer


def build_camera() -> CameraService:
    """Builds and opens the CameraService from config."""
    camera = CameraService(
        source=config.CAMERA_SOURCE,
        width=config.CAMERA_WIDTH,
        height=config.CAMERA_HEIGHT,
        fps=config.CAMERA_FPS,
        reconnect_delay=config.CAMERA_RECONNECT_DELAY,
        max_reconnects=config.CAMERA_MAX_RECONNECTS,
    )
    if not camera.open():
        logger.error("Could not open camera: %s", camera.last_error)
        sys.exit(1)
    return camera


def build_system():
    """
    Composition root: constructs and wires all components.
    Returns a ready-to-start (worker, renderer) tuple.
    """
    # ── 1. Vision infrastructure ────────────────────────────────────────
    logger.info("Initializing vision model...")
    vision = InsightFaceAdapter(
        model_name="buffalo_l",
        detection_size=(640, 640),
        min_det_score=0.5,
        gpu_id=0,
    )

    # ── 2. Load known persons ───────────────────────────────────────────
    logger.info("Loading known face database from: %s", config.FACES_DIR)
    loader = KnownPersonLoader(vision)
    known_persons = loader.load(config.FACES_DIR)
    logger.info("Registered %d identities.", len(known_persons))

    # ── 3. Database infrastructure ──────────────────────────────────────
    db_logger = SQLiteFaceLogger()

    # ── 4. Audio infrastructure ─────────────────────────────────────────
    alert_player = build_alert_player(config.SOUND_FILE)

    # ── 5. Use cases (inject infrastructure) ────────────────────────────
    recognize_use_case = RecognizeFaceUseCase(
        known_persons=known_persons,
        threshold=config.RECOGNITION_THRESHOLD,
        cache=FaceMemoryCache(ttl_seconds=config.FACE_MEMORY_TTL),
    )

    log_use_case = LogFaceUseCase(
        db_log_fn=db_logger.log_face,
        cooldown_secs=config.LOG_COOLDOWN_SECS,
    )

    alert_use_case = AlertWantedUseCase(
        wanted_persons=config.WANTED_PERSONS,
        play_alert_fn=alert_player.play,
        cooldown_secs=config.ALERT_COOLDOWN_SECS,
    )

    # ── 6. Presentation ──────────────────────────────────────────────────
    worker = RecognitionWorker(
        vision_adapter=vision,
        recognize_use_case=recognize_use_case,
        log_use_case=log_use_case,
        alert_use_case=alert_use_case,
        process_every_n=3,
        sleep_ms=33,
    )

    renderer = FrameRenderer()

    return worker, renderer


def run_camera_loop(
    camera: CameraService,
    worker: RecognitionWorker,
    renderer: FrameRenderer,
) -> None:
    """
    Presentation entry point: reads frames via CameraService, feeds them
    to the recognition worker, draws results, and exits cleanly on ESC.

    Press 'C' to cycle through CAMERA_SOURCES at runtime.
    """
    window_name = "Face Recognition System  [ESC quit · C switch camera]"
    source_idx = 0  # index into config.CAMERA_SOURCES

    logger.info("Camera active: %s  — Press ESC to quit, C to switch camera.", camera.source_label)

    try:
        while True:
            success, frame = camera.get_frame()

            if not success:
                if not camera.is_open:
                    # Camera gave up after max reconnects
                    logger.error("Camera disconnected permanently. Exiting.")
                    break
                # Reconnect in progress — skip this iteration
                continue

            # Feed latest frame to background recognition thread
            worker.submit_frame(frame)

            # Draw latest results (produced asynchronously) onto frame
            renderer.render(frame, worker.latest_results)

            # Show camera label on frame
            cv2.putText(
                frame,
                f"[{camera.source_label}]",
                (frame.shape[1] - 260, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (180, 180, 180),
                1,
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                logger.info("ESC pressed — shutting down.")
                break
            elif key == ord("c") or key == ord("C"):
                _cycle_camera(camera, source_idx)
                sources = config.CAMERA_SOURCES
                if sources:
                    source_idx = (source_idx + 1) % len(sources)

    finally:
        camera.release()
        cv2.destroyAllWindows()


def _cycle_camera(camera: CameraService, current_idx: int) -> None:
    """Cycles to the next camera in CAMERA_SOURCES."""
    sources = config.CAMERA_SOURCES
    if not sources or len(sources) < 2:
        logger.info("Camera switching disabled (CAMERA_SOURCES has < 2 entries).")
        return

    next_idx = (current_idx + 1) % len(sources)
    next_source = sources[next_idx]
    logger.info("Switching to camera source [%d]: %s", next_idx, next_source)

    if camera.switch_source(next_source):
        logger.info("Now using: %s", camera.source_label)
    else:
        logger.warning("Switch failed — staying on: %s", camera.source_label)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    worker, renderer = build_system()
    camera = build_camera()

    worker.start()
    try:
        run_camera_loop(camera, worker, renderer)
    finally:
        worker.stop()
        logger.info("System shutdown complete.")
