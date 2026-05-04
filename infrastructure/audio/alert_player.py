"""
infrastructure/audio/alert_player.py

Infrastructure adapter responsible for playing audio alerts
when a wanted person is detected.

Three implementations are provided:
  - PygameAlertPlayer   → plays a .wav or .mp3 file via pygame
  - WinsoundAlertPlayer → uses winsound.Beep on Windows as a fallback
  - BeepAlertPlayer     → uses the terminal bell (last resort)

The AlertWantedUseCase is injected with a callable `play_alert_fn(name)`
so it never depends on this file directly.
"""

import logging
import os
import sys
import threading
import time

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# pygame-based player (preferred, requires: pip install pygame)
# ---------------------------------------------------------------------------

class PygameAlertPlayer:
    """
    Plays a sound file (WAV/MP3) when a wanted person is detected.
    Playback runs in a background thread so it never blocks the camera loop.

    Args:
        sound_file:  Path to the audio file to play.
                     If the file does not exist, the player logs a warning
                     and falls back to a console beep.
    """

    def __init__(self, sound_file: str):
        self._sound_file = sound_file
        self._mixer_ready = False
        self._pygame = None
        self._lock = threading.Lock()
        self._init_mixer()

    def play(self, name: str) -> None:
        """
        Plays the alert sound in a background thread.
        name is provided for logging; it is not used for audio selection
        (extend here if you want per-person sounds).
        """
        logger.warning(
            "🔊 [AUDIO ALERT] Playing alert for wanted person: '%s'", name
        )
        thread = threading.Thread(target=self._play_async, args=(name,), daemon=True)
        thread.start()

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _init_mixer(self) -> None:
        try:
            import pygame
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=2048)
            self._pygame = pygame
            self._mixer_ready = True
            logger.info(
                "✅ pygame mixer initialized — sound file: %s (exists=%s)",
                self._sound_file,
                os.path.exists(self._sound_file),
            )
        except ImportError:
            logger.warning("pygame not installed — run: pip install pygame")
        except Exception as exc:
            logger.warning("pygame mixer failed to init: %s", exc)

    def _play_async(self, name: str) -> None:
        """Background thread: load and play the alert sound."""
        if not self._mixer_ready:
            logger.warning("Mixer not ready — falling back to system beep.")
            _system_beep()
            return

        if not os.path.exists(self._sound_file):
            logger.warning(
                "⚠ Alert sound file NOT FOUND: %s — using system beep.", self._sound_file
            )
            _system_beep()
            return

        with self._lock:  # prevent overlapping plays
            try:
                logger.info("  ▶ Loading sound: %s", self._sound_file)
                sound = self._pygame.mixer.Sound(self._sound_file)
                sound.play()
                logger.info("  ▶ Sound playing for '%s' …", name)

                # Wait for playback to finish before exiting thread
                while self._pygame.mixer.get_busy():
                    self._pygame.time.wait(50)

                logger.info("  ▶ Sound finished for '%s'.", name)
            except Exception as exc:
                logger.error("Failed to play alert sound: %s", exc)
                _system_beep()


# ---------------------------------------------------------------------------
# Windows winsound fallback
# ---------------------------------------------------------------------------

class WinsoundAlertPlayer:
    """
    Uses winsound.Beep on Windows as a fallback alert.
    Produces an audible system beep without needing an audio file.
    """

    def play(self, name: str) -> None:
        logger.warning("🔔 [WINSOUND ALERT] Wanted person detected: %s", name)
        thread = threading.Thread(target=self._beep_async, daemon=True)
        thread.start()

    @staticmethod
    def _beep_async() -> None:
        try:
            import winsound
            # Three short beeps
            for _ in range(3):
                winsound.Beep(1000, 300)
                time.sleep(0.1)
        except Exception as exc:
            logger.warning("winsound failed: %s — using terminal bell.", exc)
            print("\a", end="", flush=True)


# ---------------------------------------------------------------------------
# No-dependency fallback (terminal bell)
# ---------------------------------------------------------------------------

class BeepAlertPlayer:
    """
    Plays a terminal bell (\a) as an alert.  No audio file or external
    library needed.  Often inaudible on modern systems.
    """

    def play(self, name: str) -> None:
        logger.warning("🔔 [BEEP ALERT] Wanted person detected: %s", name)
        print("\a", end="", flush=True)


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _system_beep() -> None:
    """Best-effort system beep — tries winsound on Windows, else terminal bell."""
    if sys.platform == "win32":
        try:
            import winsound
            winsound.Beep(1000, 500)
            return
        except Exception:
            pass
    print("\a", end="", flush=True)


# ---------------------------------------------------------------------------
# Factory helper
# ---------------------------------------------------------------------------

def build_alert_player(sound_file: str = "") -> object:
    """
    Returns the best available alert player.

    Priority:
      1. PygameAlertPlayer  (if pygame installed AND sound file exists)
      2. WinsoundAlertPlayer (Windows fallback — audible beeps)
      3. BeepAlertPlayer     (terminal bell — last resort)

    Usage:
        player = build_alert_player("alert.mp3")
        # inject player.play into AlertWantedUseCase
    """
    logger.info("Building alert player — sound_file='%s'", sound_file)

    # 1. Try pygame if sound file exists
    if sound_file and os.path.exists(sound_file):
        try:
            import pygame  # noqa: F401 — just test availability
            logger.info("✅ Using PygameAlertPlayer with '%s'", sound_file)
            return PygameAlertPlayer(sound_file)
        except ImportError:
            logger.warning("pygame not installed — skipping PygameAlertPlayer.")
    else:
        logger.warning(
            "Sound file not found at '%s' — cannot use PygameAlertPlayer.", sound_file
        )

    # 2. Try winsound on Windows
    if sys.platform == "win32":
        try:
            import winsound  # noqa: F401
            logger.info("Using WinsoundAlertPlayer (Windows beep fallback).")
            return WinsoundAlertPlayer()
        except ImportError:
            pass

    # 3. Terminal bell
    logger.info("Using BeepAlertPlayer (terminal bell — last resort).")
    return BeepAlertPlayer()
