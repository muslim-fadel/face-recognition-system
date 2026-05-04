"""
infrastructure/vision/insightface_adapter.py

Infrastructure adapter that wraps InsightFace (ArcFace buffalo_l model)
and translates its raw output into clean domain entities.

Responsibilities:
  - Initialize the InsightFace model once (GPU or CPU)
  - Detect faces in a frame
  - Extract embeddings
  - Convert results into DetectedFace domain entities
  - Load a folder of reference images and return KnownPerson entities
  - Validate the dataset structure and log warnings

Nothing in this file knows about databases, audio, or UI.
"""

import os
import logging
from typing import List, Optional

import cv2
import numpy as np

from insightface.app import FaceAnalysis

from domain.entities.face import BoundingBox, DetectedFace
from domain.entities.known_person import KnownPerson

logger = logging.getLogger(__name__)


class InsightFaceAdapter:
    """
    Wraps InsightFace to provide clean domain-level face detection
    and embedding extraction.

    Args:
        model_name:       InsightFace model pack name (default: buffalo_l).
        detection_size:   Input resolution for the detector (H, W).
        min_det_score:    Minimum detection confidence to keep a face.
        gpu_id:           GPU device id; -1 forces CPU.
    """

    def __init__(
        self,
        model_name: str = "buffalo_l",
        detection_size: tuple = (640, 640),
        min_det_score: float = 0.5,
        gpu_id: int = 0,
    ):
        self._min_det_score = min_det_score
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if gpu_id >= 0
            else ["CPUExecutionProvider"]
        )

        logger.info("Loading InsightFace model '%s'...", model_name)
        self._model = FaceAnalysis(name=model_name, providers=providers)
        self._model.prepare(ctx_id=gpu_id, det_size=detection_size)
        logger.info("InsightFace model ready.")

    # ------------------------------------------------------------------
    # Public API used by infrastructure / application layers
    # ------------------------------------------------------------------

    def detect(self, bgr_frame: np.ndarray) -> List[DetectedFace]:
        """
        Runs face detection + embedding extraction on a BGR frame.
        Returns a list of DetectedFace domain entities, filtered by
        min_det_score and sorted largest-to-smallest.
        """
        raw_faces = self._model.get(bgr_frame)

        detected: List[DetectedFace] = []
        for face in raw_faces:
            score = float(face.det_score)
            if score < self._min_det_score:
                continue

            bbox_arr = face.bbox.astype(int)
            bbox = BoundingBox(
                x1=int(bbox_arr[0]),
                y1=int(bbox_arr[1]),
                x2=int(bbox_arr[2]),
                y2=int(bbox_arr[3]),
            )
            detected.append(
                DetectedFace(
                    bbox=bbox,
                    embedding=face.embedding.copy(),
                    detection_score=score,
                )
            )

        # Largest face first (most likely the primary subject)
        detected.sort(key=lambda f: f.bbox.area, reverse=True)
        return detected

    def embedding_from_image(self, bgr_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extracts an embedding from a single image.
        Returns the L2-normalized embedding of the largest detected face, or None.
        """
        faces = self._model.get(bgr_image)
        if not faces:
            return None
        # Pick the largest face
        best = max(faces, key=lambda f: (f.bbox[2]-f.bbox[0]) * (f.bbox[3]-f.bbox[1]))
        emb = best.embedding.copy()

        # L2-normalize individual embedding BEFORE averaging
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        return emb


class KnownPersonLoader:
    """
    Scans a directory of person-named sub-folders, extracts embeddings
    from all images in each folder, and returns a list of KnownPerson
    domain entities with averaged, L2-normalized embeddings.

    Expected folder structure:
        faces/
          ├── Alice/
          │     ├── img1.jpg
          │     └── img2.png
          └── Bob/
                └── portrait.jpg
    """

    VALID_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

    def __init__(self, adapter: InsightFaceAdapter):
        self._adapter = adapter

    def load(self, faces_dir: str) -> List[KnownPerson]:
        """
        Loads all registered identities from faces_dir.
        Validates dataset structure and logs comprehensive diagnostics.
        Skips folders with no valid face images.
        """
        # ── Dataset validation ──────────────────────────────────────────
        if not os.path.exists(faces_dir):
            logger.error(
                "╔══════════════════════════════════════════════════╗\n"
                "║  FACES DIRECTORY NOT FOUND: %s\n"
                "║  No identities can be loaded — recognition will\n"
                "║  always return 'Unknown'.\n"
                "╚══════════════════════════════════════════════════╝",
                faces_dir,
            )
            return []

        # Check for images dumped directly in the root (common mistake)
        root_images = [
            f for f in os.listdir(faces_dir)
            if os.path.isfile(os.path.join(faces_dir, f))
            and f.lower().endswith(self.VALID_EXTENSIONS)
        ]
        if root_images:
            logger.warning(
                "⚠ Found %d image(s) directly inside '%s' — these will be IGNORED.\n"
                "  Images must be inside person-named sub-folders:\n"
                "    faces/PersonName/img1.jpg",
                len(root_images), faces_dir,
            )

        # Check for subfolders
        subdirs = [
            d for d in sorted(os.listdir(faces_dir))
            if os.path.isdir(os.path.join(faces_dir, d))
        ]
        if not subdirs:
            logger.error(
                "╔══════════════════════════════════════════════════╗\n"
                "║  NO PERSON FOLDERS found in: %s\n"
                "║  Expected structure:\n"
                "║    faces/PersonName/img1.jpg\n"
                "╚══════════════════════════════════════════════════╝",
                faces_dir,
            )
            return []

        logger.info("Found %d person folder(s) in %s", len(subdirs), faces_dir)

        # ── Load each person ────────────────────────────────────────────
        known: List[KnownPerson] = []

        for person_name in subdirs:
            person_dir = os.path.join(faces_dir, person_name)

            person = self._load_person(person_name, person_dir)
            if person is not None:
                known.append(person)

        # ── Summary ─────────────────────────────────────────────────────
        if not known:
            logger.error(
                "╔══════════════════════════════════════════════════╗\n"
                "║  NO VALID IDENTITIES LOADED.                    ║\n"
                "║  Recognition will always return 'Unknown'.      ║\n"
                "║  Check that faces directory has images with      ║\n"
                "║  visible faces in person-named sub-folders.     ║\n"
                "╚══════════════════════════════════════════════════╝"
            )
        else:
            logger.info(
                "✓ Loaded %d known identities from %s:",
                len(known), faces_dir,
            )
            for p in known:
                logger.info("    • %s  (embedding dim: %d)", p.name, len(p.embedding))

        return known

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _load_person(self, name: str, folder: str) -> Optional[KnownPerson]:
        """
        Loads all images for one person and returns a KnownPerson,
        or None if no valid embeddings were found.
        """
        # Import config for quality thresholds (lazy to avoid circular)
        try:
            import config
            min_w = getattr(config, "MIN_IMAGE_WIDTH", 112)
            min_h = getattr(config, "MIN_IMAGE_HEIGHT", 112)
            debug = getattr(config, "DEBUG_MODE", False)
        except ImportError:
            min_w, min_h, debug = 112, 112, False

        image_files = [
            f for f in os.listdir(folder)
            if f.lower().endswith(self.VALID_EXTENSIONS)
        ]

        if not image_files:
            logger.warning(
                "⚠ '%s' — folder is EMPTY (no images). Skipping.", name
            )
            return None

        if len(image_files) == 1:
            logger.warning(
                "⚠ '%s' — only 1 image found. For best accuracy, provide "
                "3–5 images with varied angles and lighting.", name
            )

        embeddings: List[np.ndarray] = []
        skipped_no_face = []
        skipped_low_quality = []

        for filename in image_files:
            img_path = os.path.join(folder, filename)
            img = cv2.imread(img_path)

            if img is None:
                logger.warning("  ✗ Could not read image: %s", img_path)
                continue

            h, w = img.shape[:2]

            # Quality check
            if w < min_w or h < min_h:
                skipped_low_quality.append(filename)
                logger.warning(
                    "  ⚠ LOW QUALITY: '%s' is %dx%d (minimum: %dx%d) — "
                    "embedding may be unreliable.",
                    filename, w, h, min_w, min_h,
                )

            emb = self._adapter.embedding_from_image(img)
            if emb is not None:
                embeddings.append(emb)
                if debug:
                    logger.info(
                        "  ✓ '%s/%s' — face detected, embedding extracted "
                        "(dim=%d, norm=%.4f)",
                        name, filename, len(emb), float(np.linalg.norm(emb)),
                    )
            else:
                skipped_no_face.append(filename)
                logger.warning(
                    "  ✗ '%s/%s' — NO FACE DETECTED. Image will be skipped.",
                    name, filename,
                )

        # Report summary per person
        logger.info(
            "  '%s': %d/%d images produced valid embeddings "
            "(skipped: %d no-face, %d low-quality)",
            name, len(embeddings), len(image_files),
            len(skipped_no_face), len(skipped_low_quality),
        )

        if not embeddings:
            logger.error(
                "  ✗ NO VALID EMBEDDINGS for '%s' — person will NOT be recognized.\n"
                "    Possible causes:\n"
                "      • Face not visible / too small in images\n"
                "      • Images are corrupted\n"
                "      • Side profiles or heavy occlusion",
                name,
            )
            return None

        # Compute mean embedding and re-normalize
        # (individual embeddings are already L2-normalized in embedding_from_image)
        mean_emb = np.mean(np.stack(embeddings), axis=0)
        norm = np.linalg.norm(mean_emb)
        if norm > 0:
            mean_emb = mean_emb / norm

        logger.info(
            "  ✓ Registered '%s' — %d embeddings averaged (final norm: %.4f)",
            name, len(embeddings), float(np.linalg.norm(mean_emb)),
        )
        return KnownPerson(name=name, embedding=mean_emb)

    # ------------------------------------------------------------------
    # Debug visualization (optional)
    # ------------------------------------------------------------------

    def debug_visualize_detections(self, faces_dir: str, output_dir: str = None) -> None:
        """
        Draws bounding boxes on each training image and saves
        annotated copies to output_dir (or faces_dir/_debug/).
        Useful for confirming that faces are being detected correctly.
        """
        if output_dir is None:
            output_dir = os.path.join(faces_dir, "_debug")
        os.makedirs(output_dir, exist_ok=True)

        for person_name in sorted(os.listdir(faces_dir)):
            person_dir = os.path.join(faces_dir, person_name)
            if not os.path.isdir(person_dir) or person_name.startswith("_"):
                continue

            person_out = os.path.join(output_dir, person_name)
            os.makedirs(person_out, exist_ok=True)

            for filename in os.listdir(person_dir):
                if not filename.lower().endswith(self.VALID_EXTENSIONS):
                    continue

                img_path = os.path.join(person_dir, filename)
                img = cv2.imread(img_path)
                if img is None:
                    continue

                faces = self._model.get(img)
                for face in faces:
                    bbox = face.bbox.astype(int)
                    cv2.rectangle(
                        img,
                        (int(bbox[0]), int(bbox[1])),
                        (int(bbox[2]), int(bbox[3])),
                        (0, 255, 0), 2,
                    )
                    cv2.putText(
                        img,
                        f"det={face.det_score:.2f}",
                        (int(bbox[0]), int(bbox[1]) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1,
                    )

                num = len(faces)
                label = f"{num} face(s) detected" if num else "NO FACE DETECTED"
                color = (0, 255, 0) if num else (0, 0, 255)
                cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

                out_path = os.path.join(person_out, filename)
                cv2.imwrite(out_path, img)
                logger.info("Debug image saved: %s (%s)", out_path, label)

        logger.info("Debug visualization complete → %s", output_dir)
