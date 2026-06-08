"""
enhance.py — Contrast Enhancement for Scanned Documents
=========================================================
CLAHE, adaptive thresholding, and sharpening to improve OCR accuracy.
"""

import cv2
import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


def enhance_contrast(image: np.ndarray,
                     clip_limit: float = 2.0,
                     tile_size: int = 8) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalisation).

    Works well for scanned documents with uneven lighting or faded text.

    Parameters
    ----------
    image : np.ndarray
        Input image (BGR or grayscale).
    clip_limit : float
        CLAHE clip limit (higher = more contrast).
    tile_size : int
        Grid size for adaptive histogram.

    Returns
    -------
    np.ndarray
        Enhanced image (same format as input).
    """
    if len(image.shape) == 3:
        # Convert to LAB colour space and equalise the L channel
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(clipLimit=clip_limit,
                                tileGridSize=(tile_size, tile_size))
        l_enhanced = clahe.apply(l_channel)

        enhanced = cv2.merge([l_enhanced, a, b])
        result = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    else:
        clahe = cv2.createCLAHE(clipLimit=clip_limit,
                                tileGridSize=(tile_size, tile_size))
        result = clahe.apply(image)

    log.debug("Applied CLAHE (clip=%.1f, tile=%d)", clip_limit, tile_size)
    return result


def sharpen(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """
    Apply unsharp-mask sharpening.

    Parameters
    ----------
    image : np.ndarray
        Input image.
    strength : float
        Sharpening strength (1.0 = moderate, 2.0 = aggressive).

    Returns
    -------
    np.ndarray
        Sharpened image.
    """
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=3)
    sharpened = cv2.addWeighted(image, 1.0 + strength, blurred, -strength, 0)
    log.debug("Applied sharpening (strength=%.1f)", strength)
    return sharpened


def adaptive_binarize(image: np.ndarray,
                      block_size: int = 31,
                      c: int = 10) -> np.ndarray:
    """
    Convert to binary using adaptive thresholding.

    Useful for images with uneven illumination.  Returns a grayscale image.

    Parameters
    ----------
    image : np.ndarray
        Input image (BGR or grayscale).
    block_size : int
        Size of the neighbourhood area (must be odd).
    c : int
        Constant subtracted from the mean.

    Returns
    -------
    np.ndarray
        Binary (grayscale) image.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY, block_size, c
    )

    log.debug("Adaptive binarization (block=%d, C=%d)", block_size, c)
    return binary


def preprocess_for_ocr(image: np.ndarray,
                       do_enhance: bool = True,
                       do_denoise: bool = True,
                       denoise_strength: int = 10) -> np.ndarray:
    """
    Full preprocessing pipeline for a page image before OCR.

    Applies: denoise → contrast enhancement.
    Does NOT binarize (PaddleOCR handles that internally).

    Parameters
    ----------
    image : np.ndarray
        Input BGR image.
    do_enhance : bool
        Apply CLAHE contrast enhancement.
    do_denoise : bool
        Apply non-local means denoising.
    denoise_strength : int
        Denoising strength parameter.

    Returns
    -------
    np.ndarray
        Preprocessed BGR image.
    """
    result = image.copy()

    if do_denoise:
        from preprocessing.denoise import denoise
        result = denoise(result, strength=denoise_strength)

    if do_enhance:
        result = enhance_contrast(result)

    return result
