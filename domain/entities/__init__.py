# domain/entities/__init__.py
from .face import BoundingBox, DetectedFace, RecognizedFace
from .known_person import KnownPerson

__all__ = ["BoundingBox", "DetectedFace", "RecognizedFace", "KnownPerson"]
