"""
denoise.py — Image Denoising for Scanned Documents
====================================================
Applies non-local means denoising and morphological cleanup.
"""

import cv2
import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


def denoise(image: np.ndarray, strength: int = 10) -> np.ndarray:
    """
    Denoise a document image.

    Parameters
    ----------
    image : np.ndarray
        Input image (BGR or grayscale).
    strength : int
        Denoising strength (higher = more smoothing, risk of losing detail).
        Recommended: 7–15 for scanned documents.

    Returns
    -------
    np.ndarray
        Denoised image.
    """
    if len(image.shape) == 3:
        # OpenCV 4.10+: h and hColor must be positional, not keyword arguments
        denoised = cv2.fastNlMeansDenoisingColored(
            image, None, strength, strength, 7, 21
        )
    else:
        denoised = cv2.fastNlMeansDenoising(
            image, None, strength, 7, 21
        )

    log.debug("Denoised image (strength=%d)", strength)
    return denoised


def remove_small_artifacts(image: np.ndarray,
                           min_area: int = 20) -> np.ndarray:
    """
    Remove small connected components (noise specks, dots) from a
    binarised document image using morphological opening.

    Parameters
    ----------
    image : np.ndarray
        Input image (BGR or grayscale).
    min_area : int
        Minimum pixel area for a connected component to survive.

    Returns
    -------
    np.ndarray
        Cleaned image.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    _, binary = cv2.threshold(gray, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphological opening removes small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

    # Find and filter connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        opened, connectivity=8
    )
    mask = np.zeros_like(binary)
    for i in range(1, num_labels):  # skip background
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            mask[labels == i] = 255

    # Invert back and return as same type as input
    result = cv2.bitwise_not(mask)
    if len(image.shape) == 3:
        result = cv2.cvtColor(result, cv2.COLOR_GRAY2BGR)

    log.debug("Removed artifacts smaller than %d px", min_area)
    return result
