"""
layout_parser.py — Document Layout Detection via DocLayout-YOLO
================================================================
Detects structural regions (title, text, table, figure, etc.)
in page images using the DocLayout-YOLO model.

Uses GPU 1 by default (GPU 0 is for PaddleOCR).
"""


from pathlib import Path
from typing import Any

from utils.logger import get_logger

log = get_logger(__name__)

# DocStructBench class mapping
LAYOUT_CLASSES = {
    0: "Title",
    1: "Plain Text",
    2: "Abandon",           # Headers, footers, page numbers
    3: "Figure",
    4: "Figure Caption",
    5: "Table",
    6: "Table Caption",
    7: "Table Footnote",
    8: "Isolate Formula",
    9: "Formula Caption",
}


class LayoutParser:
    """
    Detect document layout regions using DocLayout-YOLO.

    Parameters
    ----------
    config : dict
        The ``layout`` section of ``config.yaml``.
    """

    def __init__(self, config: dict):
        self.config = config
        self.model_path = config.get("model_path",
            "./models/doclayout_yolo/doclayout_yolo_docstructbench_imgsz1024.pt")
        self.imgsz = config.get("imgsz", 1024)
        self.conf_threshold = config.get("conf_threshold", 0.25)
        self.iou_threshold = config.get("iou_threshold", 0.45)
        self.gpu_id = config.get("gpu_id", 1)

        self._model = None
        self._init_model()

    def _init_model(self) -> None:
        """Load the DocLayout-YOLO model."""
        model_path = Path(self.model_path)
        if not model_path.exists():
            log.warning(
                "DocLayout-YOLO weights not found at %s. "
                "Layout detection will be skipped.\n"
                "  → Run: python scripts/download_layout_model.py",
                model_path,
            )
            return

        try:
            from doclayout_yolo import YOLOv10
            self._model = YOLOv10(str(model_path))

            # Pick an available device — validate gpu_id doesn't exceed available GPUs
            try:
                import torch
                n_gpus = torch.cuda.device_count()
                if n_gpus == 0:
                    self._device = "cpu"
                    log.info("DocLayout-YOLO: no GPU found, using CPU")
                elif self.gpu_id < n_gpus:
                    self._device = f"cuda:{self.gpu_id}"
                else:
                    self._device = "cuda:0"   # fall back to first GPU
                    log.warning(
                        "DocLayout-YOLO: gpu_id=%d requested but only %d GPU(s) "
                        "available — using cuda:0", self.gpu_id, n_gpus
                    )
            except ImportError:
                self._device = "cpu"

            log.info("DocLayout-YOLO loaded from %s (device=%s)",
                     model_path, self._device)
        except Exception:
            log.exception("Failed to load DocLayout-YOLO model")
            self._device = "cpu"

    # ── Public API ──────────────────────────────────────────────────────────

    def detect_layout(self, image_path: str | Path) -> list[dict[str, Any]]:
        """
        Detect layout regions in a page image.

        Returns a list of detected regions::

            [
                {
                    "label": "Table",
                    "class_id": 5,
                    "bbox": [x1, y1, x2, y2],
                    "confidence": 0.87,
                },
                ...
            ]
        """
        if self._model is None:
            log.warning("No layout model loaded — returning empty regions")
            return []

        image_path = str(image_path)

        try:
            results = self._model.predict(
                image_path,
                imgsz=self.imgsz,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                device=self._device,
            )
        except Exception:
            log.exception("Layout detection failed on %s", image_path)
            return []

        regions = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                bbox = boxes.xyxy[i].tolist()  # [x1, y1, x2, y2]

                label = LAYOUT_CLASSES.get(cls_id, f"Unknown_{cls_id}")

                regions.append({
                    "label": label,
                    "class_id": cls_id,
                    "bbox": [round(c, 1) for c in bbox],
                    "confidence": round(conf, 4),
                })

        # Sort by y-coordinate (top to bottom)
        regions.sort(key=lambda r: r["bbox"][1])

        log.debug("Layout detection: %d regions on %s",
                  len(regions), Path(image_path).name)
        return regions

    @property
    def is_available(self) -> bool:
        """Whether the layout model is loaded and ready."""
        return self._model is not None
