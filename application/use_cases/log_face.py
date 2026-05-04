"""
application/use_cases/log_face.py

Use case: Persist a recognition event to the database
while enforcing a per-identity cooldown so we never spam the log.

The actual database call is injected as a callable, keeping this
use case free of SQLite / ORM details.
"""

import time
from typing import Callable, Dict

from domain.entities.face import RecognizedFace


class LogFaceUseCase:
    """
    Records a recognized face to persistent storage, subject to a
    per-identity cooldown window to prevent duplicate log entries.

    Args:
        db_log_fn:      Callable(name: str, similarity: float) -> None
                        Provided by the database infrastructure layer.
        cooldown_secs:  Minimum seconds between two log entries for
                        the same identity.
    """

    def __init__(self, db_log_fn: Callable[[str, float], None], cooldown_secs: float = 5.0):
        self._db_log = db_log_fn
        self._cooldown = cooldown_secs
        self._last_logged: Dict[str, float] = {}  # identity → timestamp

    def execute(self, face: RecognizedFace) -> None:
        """
        Logs the recognition event if the identity is known and
        the cooldown since the last log for that identity has elapsed.
        """
        if not face.is_known:
            return  # never log unknowns

        now = time.time()
        last = self._last_logged.get(face.identity, 0.0)

        if now - last >= self._cooldown:
            self._db_log(face.identity, face.similarity)
            self._last_logged[face.identity] = now
