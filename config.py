"""
config.py  —  Centralized Configuration

All tuneable parameters for the face recognition system live here.
Edit this file (or override via environment variables) to change
camera source, thresholds, paths, etc.

Camera source examples:
  CAMERA_SOURCE = 0                           # internal webcam
  CAMERA_SOURCE = 1                           # first external USB camera
  CAMERA_SOURCE = 2                           # second external USB camera
  CAMERA_SOURCE = "rtsp://user:pass@192.168.1.100:554/stream1"   # IP camera (RTSP)
  CAMERA_SOURCE = "http://192.168.1.100:8080/video"              # IP camera (HTTP)
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
FACES_DIR   = os.path.join(BASE_DIR, "faces123")  # FIXED: was "faces" (did not exist)

# Alert sound — the actual file is alert.mp3 in the project root.
# Previously this pointed to "assets/alert.wav" which did NOT exist.
ALERT_SOUND_PATH = os.path.join(BASE_DIR, "alert.mp3")
SOUND_FILE       = ALERT_SOUND_PATH          # backward-compatible alias

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------
CAMERA_SOURCE  = 0          # 0 = internal webcam, 1/2/… = USB, or RTSP/HTTP URL
CAMERA_WIDTH   = 1280
CAMERA_HEIGHT  = 720
CAMERA_FPS     = 30

# List of available camera sources for runtime switching (press "c").
# The system cycles through this list.  Set to None to disable switching.
CAMERA_SOURCES = [0, 1]     # e.g. [0, 1, "rtsp://..."]

# Reconnection settings (for auto-reconnect on disconnect)
CAMERA_RECONNECT_DELAY   = 2.0    # seconds between reconnection attempts
CAMERA_MAX_RECONNECTS    = 10     # max consecutive reconnection attempts

# ---------------------------------------------------------------------------
# Recognition
# ---------------------------------------------------------------------------
RECOGNITION_THRESHOLD  = 0.5     # LOWERED from 0.5 for testing; raise once verified
FACE_MEMORY_TTL        = 2.0      # seconds
LOG_COOLDOWN_SECS      = 5.0      # min seconds between DB writes per identity

# ---------------------------------------------------------------------------
# Alert
# ---------------------------------------------------------------------------
ALERT_COOLDOWN_SECS    = 5.0      # min seconds between repeated audio alerts
                                  # (was 30.0 — too long for testing)
ALERT_COOLDOWN         = ALERT_COOLDOWN_SECS     # alias used by some modules

# ---------------------------------------------------------------------------
# Debug mode — set True to enable verbose recognition logging
# ---------------------------------------------------------------------------
DEBUG_MODE = True

# ---------------------------------------------------------------------------
# Image quality thresholds (used during dataset validation)
# ---------------------------------------------------------------------------
MIN_IMAGE_WIDTH  = 112            # pixels — smaller images produce poor embeddings
MIN_IMAGE_HEIGHT = 112

# ---------------------------------------------------------------------------
# Wanted persons  —  add the identity names EXACTLY as they appear in
# the face dataset folder names.
# ---------------------------------------------------------------------------
WANTED_PERSONS = [
    "mohmmed abd",
    "ONE IRAQ",
    "pesron 1",
    "pesron 2",
    "pesron 3",
    "pesron 4",
    "pesron 5",
    "muslim",
    # ↑ These must match folder names in FACES_DIR exactly.
    # Remove any name you DON'T want alerts for.
]
