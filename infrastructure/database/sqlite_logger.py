"""
infrastructure/database/sqlite_logger.py

Infrastructure adapter for persisting face recognition events
to a local SQLite database.

Exposes a single callable `log_face(name, similarity)` that is
injected into the LogFaceUseCase — this file is the ONLY place
that knows about SQLite.
"""

import sqlite3
import logging
import os
from datetime import datetime

logger = logging.getLogger(__name__)

# Default database path relative to this file
_DEFAULT_DB_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "face_log.db"
)


class SQLiteFaceLogger:
    """
    Handles all SQLite interaction for face recognition event logging.

    Args:
        db_path:  Path to the SQLite database file.
                  Created automatically if it does not exist.
    """

    def __init__(self, db_path: str = _DEFAULT_DB_PATH):
        self._db_path = db_path
        self._init_schema()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log_face(self, name: str, similarity: float) -> None:
        """
        Persists one recognition event.  Thread-safe via a new
        connection per call (SQLite handles concurrent writes via WAL).
        """
        timestamp = datetime.now().isoformat(sep=" ", timespec="seconds")
        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute(
                    "INSERT INTO face_log (name, similarity, timestamp) VALUES (?, ?, ?)",
                    (name, round(similarity, 4), timestamp),
                )
                conn.commit()
            logger.debug("Logged: %s (sim=%.4f) at %s", name, similarity, timestamp)
        except sqlite3.Error as exc:
            logger.error("Database write failed: %s", exc)

    def get_recent_logs(self, limit: int = 50):
        """
        Returns the most recent recognition events as a list of dicts.
        Useful for a future dashboard / API endpoint.
        """
        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT * FROM face_log ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
                return [dict(row) for row in rows]
        except sqlite3.Error as exc:
            logger.error("Database read failed: %s", exc)
            return []

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        """Creates the table if it doesn't exist yet."""
        try:
            with sqlite3.connect(self._db_path) as conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS face_log (
                        id         INTEGER PRIMARY KEY AUTOINCREMENT,
                        name       TEXT    NOT NULL,
                        similarity REAL    NOT NULL,
                        timestamp  TEXT    NOT NULL
                    )
                """)
                conn.commit()
            logger.info("Database ready at: %s", self._db_path)
        except sqlite3.Error as exc:
            logger.error("Failed to initialize database: %s", exc)
            raise
