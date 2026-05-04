"""
application/use_cases/alert_wanted.py

Use case: Determine whether a recognized face belongs to a wanted person
and trigger an audio alert with cooldown protection.

Completely isolated from audio hardware — the actual sound playback
is injected as a callable so this use case remains testable and
swappable (e.g., switch from pygame to a network notification).
"""

import time
import logging
from typing import Callable, Dict, List, Set

from domain.entities.face import RecognizedFace

logger = logging.getLogger(__name__)


class AlertWantedUseCase:
    """
    Checks every RecognizedFace against a WANTED_PERSONS list.

    When a match is found:
      - Marks the face as wanted (mutates face.is_wanted in-place)
      - Plays an alert sound via the injected callable
      - Enforces a per-person cooldown to prevent alert spam

    Args:
        wanted_persons:   List of identity names that are wanted.
        play_alert_fn:    Callable(name: str) -> None
                          Provided by the audio infrastructure layer.
        cooldown_secs:    Minimum seconds between repeated alerts
                          for the same wanted person.
    """

    def __init__(
        self,
        wanted_persons: List[str],
        play_alert_fn: Callable[[str], None],
        cooldown_secs: float = 5.0,
    ):
        # Normalize names to lowercase for case-insensitive matching
        self._wanted: Set[str] = {name.lower() for name in wanted_persons}
        self._play_alert = play_alert_fn
        self._cooldown = cooldown_secs
        self._last_alerted: Dict[str, float] = {}  # name → timestamp

        logger.info(
            "AlertWantedUseCase initialized — wanted=%s, cooldown=%.1fs",
            list(self._wanted), self._cooldown,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, face: RecognizedFace) -> None:
        """
        Evaluate a single recognized face.
        Triggers an alert if the person is wanted and cooldown has passed.
        Mutates face.is_wanted so the presentation layer can render
        a visual indicator.
        """
        if not face.is_known:
            return

        # Case-insensitive comparison
        identity_lower = face.identity.lower()

        if identity_lower not in self._wanted:
            return

        # Mark as wanted so the UI can show a special indicator
        face.is_wanted = True
        logger.debug(
            "[ALERT-CHECK] '%s' is in wanted list (similarity=%.4f)",
            face.identity, face.similarity,
        )

        now = time.time()
        last = self._last_alerted.get(identity_lower, 0.0)
        elapsed = now - last

        if elapsed >= self._cooldown:
            logger.warning(
                "🚨 [ALERT] Wanted person DETECTED: '%s'  "
                "(similarity=%.4f, elapsed=%.1fs since last alert)",
                face.identity, face.similarity, elapsed,
            )
            try:
                self._play_alert(face.identity)
            except Exception as exc:
                logger.error("Failed to trigger alert for '%s': %s", face.identity, exc)
            self._last_alerted[identity_lower] = now
        else:
            logger.debug(
                "[ALERT-COOLDOWN] '%s' alert suppressed — %.1fs remaining",
                face.identity, self._cooldown - elapsed,
            )

    # ------------------------------------------------------------------
    # Management helpers
    # ------------------------------------------------------------------

    def add_wanted(self, name: str) -> None:
        """Dynamically add a name to the wanted list at runtime."""
        self._wanted.add(name.lower())
        logger.info("Added '%s' to wanted list.", name)

    def remove_wanted(self, name: str) -> None:
        """Dynamically remove a name from the wanted list."""
        self._wanted.discard(name.lower())
        logger.info("Removed '%s' from wanted list.", name)

    @property
    def wanted_persons(self) -> List[str]:
        """Returns the current wanted list (read-only copy)."""
        return list(self._wanted)
