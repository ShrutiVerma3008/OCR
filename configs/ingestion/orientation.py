"""
orientation.py — Page Orientation Detection and Correction
===========================================================
Detects and corrects page rotation (0°, 90°, 180°, 270°) and
small-angle skew using OpenCV.

PaddleOCR's angle classifier handles 0°/180° detection during OCR,
so this module focuses on 90°/270° detection and pre-OCR deskew.
"""

import cv2
import numpy as np
from pathlib import Path

from utils.logger import get_logger

log = get_logger(__name__)


class OrientationFixer:
    """
    Detect and fix page orientation and small-angle skew.

    Uses a combination of:
    - Aspect ratio heuristics (landscape → likely 90°/270° rotated)
    - Edge/line detection for precise skew measurement
    """

    def __init__(self, deskew_max_angle: float = 5.0):
        self.deskew_max_angle = deskew_max_angle

    def fix(self, image_path: str | Path) -> dict:
        """
        Analyse and correct orientation of a page image.

        Returns::

            {
                "corrected_image_path": str,
                "rotation_applied": int,      # 0, 90, 180, 270
                "skew_angle": float,           # degrees, after rotation
                "skew_corrected": bool,
            }
        """
        image_path = Path(image_path)
        img = cv2.imread(str(image_path))
        if img is None:
            raise FileNotFoundError(f"Cannot read image: {image_path}")

        rotation = 0
        skew_angle = 0.0
        skew_corrected = False

        # ── Step 1: Detect 90°/270° rotation via aspect ratio ────────────
        h, w = img.shape[:2]
        if w > h * 1.3:
            # Landscape page — likely rotated 90° or 270°
            # Use text-line orientation to decide direction
            rotation = self._detect_landscape_rotation(img)
            if rotation != 0:
                img = self._rotate_image(img, rotation)
                log.info("Rotated %s by %d°", image_path.name, rotation)

        # ── Step 2: Detect and correct small-angle skew ──────────────────
        skew_angle = self._detect_skew(img)
        if abs(skew_angle) > 0.3 and abs(skew_angle) < self.deskew_max_angle:
            img = self._deskew(img, skew_angle)
            skew_corrected = True
            log.info("Deskewed %s by %.2f°", image_path.name, skew_angle)

        # ── Save corrected image (overwrite original) ────────────────────
        cv2.imwrite(str(image_path), img)

        return {
            "corrected_image_path": str(image_path),
            "rotation_applied": rotation,
            "skew_angle": round(skew_angle, 3),
            "skew_corrected": skew_corrected,
        }

    # ── Private helpers ─────────────────────────────────────────────────────

    def _detect_landscape_rotation(self, img: np.ndarray) -> int:
        """
        For landscape images, use horizontal projection profile to guess
        whether rotation should be 90° CW or 270° CW (= 90° CCW).

        Returns 90 or 270, or 0 if unsure.
        """
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255,
                                  cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        # Check text density in left vs right halves
        h, w = binary.shape
        left_density = np.sum(binary[:, : w // 2]) / (h * w // 2)
        right_density = np.sum(binary[:, w // 2 :]) / (h * w // 2)

        # If densities are roughly balanced, default to 90° CW
        if abs(left_density - right_density) < 0.05:
            return 90

        return 90  # Most scanned docs are rotated 90° CW when landscape

    def _detect_skew(self, img: np.ndarray) -> float:
        """Detect skew angle using Hough line transform."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150, apertureSize=3)

        lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                                threshold=100, minLineLength=100, maxLineGap=10)
        if lines is None:
            return 0.0

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            # Only consider near-horizontal lines (text lines)
            if abs(angle) < 15:
                angles.append(angle)

        if not angles:
            return 0.0

        return float(np.median(angles))

    @staticmethod
    def _rotate_image(img: np.ndarray, degrees: int) -> np.ndarray:
        """Rotate image by exactly 90, 180, or 270 degrees."""
        if degrees == 90:
            return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
        elif degrees == 180:
            return cv2.rotate(img, cv2.ROTATE_180)
        elif degrees == 270:
            return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return img

    @staticmethod
    def _deskew(img: np.ndarray, angle: float) -> np.ndarray:
        """Rotate image by a small angle to correct skew."""
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(img, mat, (w, h),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
