"""
paddle_engine.py — PaddleOCR Engine Wrapper (PaddleOCR v3.6+)
===============================================================
Provides a unified interface to PaddleOCR for multilingual (Hindi + English)
OCR with fully offline operation.

Supports dual-pass mode: runs OCR once with Hindi models, once with English
models, and merges results by confidence.

NOTE: PaddleOCR v3.6 changed the API significantly:
  - No more use_gpu, gpu_id, use_angle_cls, show_log parameters
  - ocr() returns list[dict] with rec_texts, rec_scores, rec_polys keys
  - Models auto-download to ~/.paddlex/official_models/
"""

from pathlib import Path
from typing import Any

import numpy as np

from utils.logger import get_logger

log = get_logger(__name__)


class PaddleOCREngine:
    """
    Multilingual OCR engine backed by PaddleOCR v3.6+.

    Parameters
    ----------
    config : dict
        The ``ocr`` section of ``config.yaml``.
    """

    def __init__(self, config: dict):
        self.config = config
        self.dual_pass = config.get("dual_pass", True)

        use_gpu = config.get("use_gpu", False)

        # Per-language GPU IDs (fall back to shared gpu_id if not set)
        shared_gpu = config.get("gpu_id", 0)
        gpu_id_hi  = config.get("gpu_id_hi", shared_gpu)
        gpu_id_en  = config.get("gpu_id_en", shared_gpu)

        if use_gpu:
            import paddle
            if paddle.is_compiled_with_cuda():
                self._device_hi = f"gpu:{gpu_id_hi}"
                self._device_en = f"gpu:{gpu_id_en}"
                log.info("PaddleOCR GPU split — Hindi: GPU %d | English: GPU %d",
                         gpu_id_hi, gpu_id_en)
            else:
                self._device_hi = self._device_en = "cpu"
                log.warning(
                    "use_gpu=true but PaddlePaddle is not compiled with CUDA "
                    "— falling back to CPU."
                )
        else:
            self._device_hi = self._device_en = "cpu"
            log.info("PaddleOCR will use CPU")

        self._engines: dict[str, Any] = {}
        self._init_engines()

    def _init_engines(self) -> None:
        """Initialise per-language PaddleOCR engines on their assigned GPUs."""
        from paddleocr import PaddleOCR

        # ── Hindi engine on GPU 0 ────────────────────────────────────────────
        log.info("Initialising PaddleOCR (Hindi) on %s...", self._device_hi)
        self._engines["hi"] = PaddleOCR(lang="hi", device=self._device_hi)
        log.info("PaddleOCR (Hindi) ready on %s", self._device_hi)

        # ── English engine on GPU 1 ──────────────────────────────────────────
        if self.dual_pass:
            log.info("Initialising PaddleOCR (English) on %s...", self._device_en)
            self._engines["en"] = PaddleOCR(lang="en", device=self._device_en)
            log.info("PaddleOCR (English) ready on %s", self._device_en)

    # ── Public API ──────────────────────────────────────────────────────────

    def ocr_page(self, image_path: str | Path) -> list[dict[str, Any]]:
        """
        Run OCR on a single page image.

        Returns a list of detected text lines::

            [
                {
                    "text": "...",
                    "bbox": [[x1,y1], [x2,y2], [x3,y3], [x4,y4]],
                    "confidence": 0.95,
                    "language": "hi"
                },
                ...
            ]
        """
        image_path = str(image_path)

        # Run Hindi pass
        hi_results = self._run_engine("hi", image_path)
        log.debug("Hindi pass: %d lines detected", len(hi_results))

        if not self.dual_pass:
            return hi_results

        # Run English pass
        en_results = self._run_engine("en", image_path)
        log.debug("English pass: %d lines detected", len(en_results))

        # Merge: for overlapping bboxes, keep the result with higher confidence
        merged = self._merge_results(hi_results, en_results)
        log.debug("Merged: %d lines after dedup", len(merged))
        return merged

    # ── Private helpers ─────────────────────────────────────────────────────

    def _run_engine(self, lang: str, image_path: str) -> list[dict[str, Any]]:
        """Run a single PaddleOCR engine and normalise output to our format."""
        engine = self._engines.get(lang)
        if engine is None:
            return []

        try:
            raw = engine.ocr(image_path)
        except Exception:
            log.exception("PaddleOCR (%s) failed on %s", lang, image_path)
            return []

        results = []

        if not raw:
            return results

        # PaddleOCR v3.6 returns list[dict] where each dict has:
        #   rec_texts: list[str]
        #   rec_scores: list[float]
        #   rec_polys: list[ndarray]  (each is a 4×2 array of polygon points)
        for page_result in raw:
            if isinstance(page_result, dict):
                texts = page_result.get("rec_texts", [])
                scores = page_result.get("rec_scores", [])
                polys = page_result.get("rec_polys", [])

                for i in range(len(texts)):
                    text = texts[i] if i < len(texts) else ""
                    score = float(scores[i]) if i < len(scores) else 0.0

                    if not text.strip():
                        continue

                    # Convert polygon to our bbox format
                    if i < len(polys):
                        poly = polys[i]
                        if isinstance(poly, np.ndarray):
                            bbox = poly.tolist()
                        elif isinstance(poly, str):
                            # Sometimes returned as string repr
                            bbox = [[0, 0], [0, 0], [0, 0], [0, 0]]
                        else:
                            bbox = list(poly) if poly else [[0, 0], [0, 0], [0, 0], [0, 0]]
                    else:
                        bbox = [[0, 0], [0, 0], [0, 0], [0, 0]]

                    results.append({
                        "text": text.strip(),
                        "bbox": bbox,
                        "confidence": round(score, 4),
                        "language": lang,
                    })

            elif isinstance(page_result, list):
                # Legacy format: list of [bbox, (text, score)]
                for line in page_result:
                    if not line or len(line) < 2:
                        continue
                    bbox = line[0]
                    text = line[1][0] if isinstance(line[1], (list, tuple)) else str(line[1])
                    conf = float(line[1][1]) if isinstance(line[1], (list, tuple)) and len(line[1]) > 1 else 0.0

                    if not text.strip():
                        continue

                    results.append({
                        "text": text.strip(),
                        "bbox": bbox,
                        "confidence": round(conf, 4),
                        "language": lang,
                    })

        return results

    def _merge_results(self,
                       primary: list[dict],
                       secondary: list[dict],
                       iou_threshold: float = 0.5) -> list[dict]:
        """
        Merge two sets of OCR results.

        For overlapping detections (IoU > threshold), keep the one with
        higher confidence.  Non-overlapping detections from both sets are
        kept.
        """
        if not secondary:
            return primary
        if not primary:
            return secondary

        merged = list(primary)

        for sec in secondary:
            sec_box = self._quad_to_rect(sec["bbox"])
            best_iou = 0.0
            best_idx = -1

            for i, pri in enumerate(merged):
                pri_box = self._quad_to_rect(pri["bbox"])
                iou = self._compute_iou(pri_box, sec_box)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = i

            if best_iou >= iou_threshold:
                # Overlapping — keep higher confidence
                if sec["confidence"] > merged[best_idx]["confidence"]:
                    merged[best_idx] = sec
            else:
                # Non-overlapping — add the secondary result
                merged.append(sec)

        return merged

    @staticmethod
    def _quad_to_rect(quad: list) -> tuple[float, float, float, float]:
        """Convert a 4-point quadrilateral to (x1, y1, x2, y2) bounding box."""
        try:
            xs = [p[0] for p in quad]
            ys = [p[1] for p in quad]
            return (min(xs), min(ys), max(xs), max(ys))
        except (TypeError, IndexError):
            return (0, 0, 0, 0)

    @staticmethod
    def _compute_iou(box_a: tuple, box_b: tuple) -> float:
        """Compute IoU between two (x1,y1,x2,y2) boxes."""
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])

        inter = max(0, x2 - x1) * max(0, y2 - y1)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter

        return inter / union if union > 0 else 0.0
