"""
domain/entities/face.py

Core domain entity representing a detected face in a frame.
No dependencies on infrastructure or frameworks — pure business data.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple
import time


@dataclass
class BoundingBox:
    """Represents the pixel coordinates of a face bounding box."""
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> Tuple[float, float]:
        """Returns the center point of the bounding box."""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    @property
    def area(self) -> int:
        """Returns the pixel area of the bounding box."""
        return (self.x2 - self.x1) * (self.y2 - self.y1)


@dataclass
class DetectedFace:
    """
    Represents a single detected face before identity recognition.
    Produced by the vision infrastructure layer.
    """
    bbox: BoundingBox
    embedding: object          # numpy array — treated as opaque in domain
    detection_score: float     # confidence that this is a real face (0–1)
    detected_at: float = field(default_factory=time.time)


@dataclass
class RecognizedFace:
    """
    Represents a face AFTER identity has been resolved.
    Produced by the RecognizeFace use case.
    """
    bbox: BoundingBox
    identity: str              # "Unknown" if no match
    similarity: float          # cosine similarity to best match (0–1)
    is_known: bool             # True if similarity exceeded threshold
    is_wanted: bool = False    # flagged by alert use case
    recognized_at: float = field(default_factory=time.time)
