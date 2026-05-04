"""
domain/entities/known_person.py

Represents a registered identity in the face recognition system.
Holds the averaged embedding used for comparison.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class KnownPerson:
    """
    A registered identity with a normalized mean embedding
    computed from one or more reference images.
    """
    name: str
    embedding: np.ndarray   # L2-normalized mean embedding vector

    def similarity_to(self, query_embedding: np.ndarray) -> float:
        """
        Computes cosine similarity between this identity's embedding
        and a query embedding. Both must be L2-normalized.
        """
        return float(np.dot(self.embedding, query_embedding))
