"""
application/use_cases/recognize_face.py

Use case: Given a DetectedFace, resolve its identity by comparing
its embedding against the known-person registry.

Also manages the face memory cache to avoid redundant GPU calls
when the same face is still on screen.
"""

import time
import math
import logging
from typing import List, Optional

import numpy as np

from domain.entities.face import BoundingBox, DetectedFace, RecognizedFace
from domain.entities.known_person import KnownPerson

logger = logging.getLogger(__name__)

# Lazy-import config for DEBUG_MODE
def _is_debug() -> bool:
    try:
        import config
        return getattr(config, "DEBUG_MODE", False)
    except ImportError:
        return False


# ---------------------------------------------------------------------------
# Face Memory Cache
# ---------------------------------------------------------------------------

class _FaceMemoryEntry:
    """A single cached recognition result tied to a screen position."""

    def __init__(self, bbox: BoundingBox, identity: str, expires_at: float):
        self.bbox = bbox
        self.identity = identity
        self.expires_at = expires_at

    def is_expired(self, now: float) -> bool:
        return now > self.expires_at


class FaceMemoryCache:
    """
    Short-lived cache that remembers recently recognized identities by
    their bounding-box position.  Avoids running ArcFace on every frame
    for faces that haven't moved significantly.
    """

    def __init__(self, ttl_seconds: float = 2.0, position_threshold: float = 50.0):
        self._ttl = ttl_seconds
        self._pos_threshold = position_threshold
        self._entries: List[_FaceMemoryEntry] = []

    def lookup(self, bbox: BoundingBox) -> Optional[str]:
        """
        Returns cached identity if a recent match exists near bbox,
        otherwise returns None.
        """
        now = time.time()
        for entry in self._entries:
            if not entry.is_expired(now) and self._is_same_position(bbox, entry.bbox):
                return entry.identity
        return None

    def store(self, bbox: BoundingBox, identity: str) -> None:
        """Saves a recognized identity at this position into the cache."""
        self._entries.append(
            _FaceMemoryEntry(bbox, identity, expires_at=time.time() + self._ttl)
        )

    def evict_expired(self) -> None:
        """Removes stale entries.  Call this periodically to save memory."""
        now = time.time()
        self._entries = [e for e in self._entries if not e.is_expired(now)]

    @staticmethod
    def _is_same_position(bbox1: BoundingBox, bbox2: BoundingBox) -> bool:
        """
        Two bounding boxes belong to the 'same' face if their centers
        are within position_threshold pixels of each other.
        """
        cx1, cy1 = bbox1.center
        cx2, cy2 = bbox2.center
        return math.hypot(cx1 - cx2, cy1 - cy2) < 50.0


# ---------------------------------------------------------------------------
# Use Case
# ---------------------------------------------------------------------------

class RecognizeFaceUseCase:
    """
    Core business use case:
      1. Check face memory cache → fast path (no GPU).
      2. Run embedding comparison against known persons → slow path.
      3. Return a RecognizedFace with resolved identity.

    Dependencies are injected; this class knows nothing about InsightFace,
    databases, or cameras.
    """

    def __init__(
        self,
        known_persons: List[KnownPerson],
        threshold: float = 0.5,
        cache: Optional[FaceMemoryCache] = None,
    ):
        self._known_persons = known_persons
        self._threshold = threshold
        self._cache = cache or FaceMemoryCache()

        # Pre-stack embeddings as a matrix for fast batch dot-product
        if known_persons:
            self._embedding_matrix = np.stack(
                [p.embedding for p in known_persons]
            )
        else:
            self._embedding_matrix = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, detected_face: DetectedFace) -> RecognizedFace:
        """
        Resolves the identity of a single detected face.
        Returns a RecognizedFace (identity may be 'Unknown').
        """
        bbox = detected_face.bbox

        # --- Fast path: already seen this face recently ---
        cached_identity = self._cache.lookup(bbox)
        if cached_identity is not None:
            return RecognizedFace(
                bbox=bbox,
                identity=cached_identity,
                similarity=1.0,    # similarity unknown from cache, use 1.0
                is_known=(cached_identity != "Unknown"),
            )

        # --- Slow path: embedding comparison ---
        identity, similarity = self._match_embedding(detected_face.embedding)
        is_known = similarity >= self._threshold

        if is_known:
            self._cache.store(bbox, identity)
        else:
            identity = "Unknown"

        self._cache.evict_expired()

        return RecognizedFace(
            bbox=bbox,
            identity=identity,
            similarity=similarity,
            is_known=is_known,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _match_embedding(self, query_embedding: np.ndarray):
        """
        Computes cosine similarity against all known persons.
        Returns (best_name, best_similarity).
        Logs all similarity scores when DEBUG_MODE is active.
        """
        if self._embedding_matrix is None or len(self._known_persons) == 0:
            return "Unknown", 0.0

        # Normalize query
        norm = np.linalg.norm(query_embedding)
        if norm == 0:
            return "Unknown", 0.0
        normalized = query_embedding / norm

        # Batch cosine similarity
        similarities = np.dot(self._embedding_matrix, normalized)
        best_idx = int(np.argmax(similarities))
        best_sim = float(similarities[best_idx])

        # ── Debug: print similarity scores for all candidates ──
        if _is_debug():
            scores = [
                (self._known_persons[i].name, float(similarities[i]))
                for i in range(len(self._known_persons))
            ]
            scores.sort(key=lambda x: x[1], reverse=True)
            score_lines = "  ".join(
                f"{name}: {sim:.4f}" for name, sim in scores
            )
            match_status = (
                f"MATCH (>={self._threshold})"
                if best_sim >= self._threshold
                else f"NO MATCH (<{self._threshold})"
            )
            logger.debug(
                "[DEBUG-RECOGNIZE] %s | Best: %s (%.4f) | All: %s",
                match_status,
                self._known_persons[best_idx].name,
                best_sim,
                score_lines,
            )

        return self._known_persons[best_idx].name, best_sim
