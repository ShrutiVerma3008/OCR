"""
deskew.py — Skew Detection and Correction
===========================================
Complementary to orientation.py — provides a standalone deskew function
that can be used in the preprocessing pipeline.
"""

import cv2
import numpy as np
from pathlib import Path

from utils.logger import get_logger

log = get_logger(__name__)


def detect_skew_angle(image: np.ndarray) -> float:
    """
    Estimate the skew angle of a document image using projection profile.

    Returns the angle in degrees (positive = clockwise).
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    # Binarize
    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Find coordinates of all non-zero pixels
    coords = np.column_stack(np.where(binary > 0))
    if len(coords) < 50:
        return 0.0

    # Fit a minimum area bounding box — its angle gives the skew
    rect = cv2.minAreaRect(coords)
    angle = rect[-1]

    # cv2.minAreaRect returns angles in [-90, 0)
    if angle < -45:
        angle = 90 + angle

    return float(angle)


def deskew(image: np.ndarray, max_angle: float = 5.0) -> tuple[np.ndarray, float]:
    """
    Detect and correct skew in a document image.

    Parameters
    ----------
    image : np.ndarray
        Input image (BGR or grayscale).
    max_angle : float
        Only correct skew if the detected angle is below this threshold.

    Returns
    -------
    corrected : np.ndarray
        The deskewed image.
    angle : float
        The detected skew angle (degrees).
    """
    angle = detect_skew_angle(image)

    if abs(angle) < 0.3:
        log.debug("Skew angle %.2f° is negligible — no correction", angle)
        return image, angle

    if abs(angle) > max_angle:
        log.warning("Skew angle %.2f° exceeds max (%.1f°) — not correcting",
                     angle, max_angle)
        return image, angle

    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    corrected = cv2.warpAffine(image, mat, (w, h),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)

    log.debug("Deskewed by %.2f°", angle)
    return corrected, angle
