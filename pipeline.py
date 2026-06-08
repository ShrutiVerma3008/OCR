"""
pipeline.py — Milestone 1 Pipeline Orchestrator
==================================================
Chains all modules together:

    PDF → Ingest → Orient → Preprocess → OCR → Layout → Blocks → Classify

Produces a structured JSON result per PDF with full auditability.
"""

import time
from pathlib import Path
from typing import Any

import cv2

from ingestion.ingestor import PDFIngestor
from ingestion.orientation import OrientationFixer
from preprocessing.enhance import preprocess_for_ocr
from ocr.paddle_engine import PaddleOCREngine
from ocr.layout_parser import LayoutParser
from ocr.block_builder import BlockBuilder
from classification.classifier import SectionClassifier
from utils.file_utils import find_pdfs, ensure_dir, load_config
from utils.json_utils import save_json
from utils.logger import get_logger

log = get_logger(__name__)


class Pipeline:
    """
    End-to-end document processing pipeline (Milestone 1).

    Parameters
    ----------
    config_path : str | Path
        Path to ``config.yaml``.
    """

    def __init__(self, config_path: str | Path = "config.yaml"):
        self.config = load_config(config_path)

        paths = self.config["paths"]
        self.input_dir = Path(paths["input_dir"])
        self.output_dir = Path(paths["output_dir"])

        preproc = self.config.get("preprocessing", {})
        self.do_deskew = preproc.get("deskew", True)
        self.do_denoise = preproc.get("denoise", True)
        self.do_enhance = preproc.get("enhance_contrast", True)
        self.denoise_strength = preproc.get("denoise_strength", 10)
        self.deskew_max_angle = preproc.get("deskew_max_angle", 5.0)

        self.save_intermediates = self.config.get(
            "processing", {}
        ).get("save_intermediates", True)

        # ── Initialise sub-modules ──────────────────────────────────────
        log.info("Initialising pipeline modules...")

        self.ingestor = PDFIngestor(
            output_dir=self.output_dir,
            dpi=self.config["ocr"].get("dpi", 300),
        )
        self.orientation_fixer = OrientationFixer(
            deskew_max_angle=self.deskew_max_angle,
        )
        self.ocr_engine = PaddleOCREngine(self.config["ocr"])
        self.layout_parser = LayoutParser(self.config["layout"])
        self.block_builder = BlockBuilder()
        self.classifier = SectionClassifier(self.config["classification"])

        log.info("Pipeline initialised ✓")

    # ── Public API ──────────────────────────────────────────────────────────

    def process_pdf(self, pdf_path: str | Path) -> dict[str, Any]:
        """
        Run the full Milestone 1 pipeline on a single PDF.

        Returns the structured result dict and saves it to disk.
        """
        pdf_path = Path(pdf_path)
        pdf_start = time.time()
        log.info("═" * 60)
        log.info("Processing: %s", pdf_path.name)
        log.info("═" * 60)

        # ── Step 1: Ingest PDF → page images ────────────────────────────
        log.info("Step 1/5: Ingesting PDF...")
        manifest = self.ingestor.ingest(pdf_path)

        stem = pdf_path.stem
        pdf_output = ensure_dir(self.output_dir / stem)

        all_ocr_raw: list[dict] = []
        all_layout_raw: list[dict] = []
        all_pages: list[dict] = []

        for page_info in manifest["pages"]:
            page_num = page_info["page_num"]
            image_path = page_info["image_path"]
            page_start = time.time()

            log.info("── Page %d/%d ──", page_num, manifest["page_count"])

            try:
                # ── Step 2: Orientation fix ──────────────────────────────────
                orientation_result = self.orientation_fixer.fix(image_path)

                # ── Step 3: Preprocess ───────────────────────────────────────
                img = cv2.imread(image_path)
                if img is not None and (self.do_denoise or self.do_enhance):
                    img = preprocess_for_ocr(
                        img,
                        do_enhance=self.do_enhance,
                        do_denoise=self.do_denoise,
                        denoise_strength=self.denoise_strength,
                    )
                    cv2.imwrite(image_path, img)

                # ── Step 4: OCR ──────────────────────────────────────────────
                log.info("  OCR...")
                ocr_lines = self.ocr_engine.ocr_page(image_path)
                all_ocr_raw.append({
                    "page": page_num,
                    "lines": ocr_lines,
                })

                # ── Step 5: Layout detection ─────────────────────────────────
                log.info("  Layout detection...")
                layout_regions = self.layout_parser.detect_layout(image_path)
                all_layout_raw.append({
                    "page": page_num,
                    "regions": layout_regions,
                })

                # ── Step 6: Block building ───────────────────────────────────
                blocks = self.block_builder.build_blocks(
                    page_num, ocr_lines, layout_regions
                )

                # ── Step 7: Classification ───────────────────────────────────
                log.info("  Classifying %d blocks...", len(blocks))
                classified = self.classifier.classify_blocks(blocks)

                # ── Assemble page result ─────────────────────────────────────
                page_blocks = []
                for cls_block in classified:
                    page_blocks.append({
                        "block_id": cls_block.block_id,
                        "text": cls_block.text,
                        "bbox": next(
                            (b["bbox"] for b in blocks
                             if b["block_id"] == cls_block.block_id),
                            None
                        ),
                        "layout_label": next(
                            (b["layout_label"] for b in blocks
                             if b["block_id"] == cls_block.block_id),
                            "Unknown"
                        ),
                        "ocr_confidence": next(
                            (b["ocr_confidence"] for b in blocks
                             if b["block_id"] == cls_block.block_id),
                            0.0
                        ),
                        "classification": cls_block.classification.model_dump(),
                    })

                page_elapsed = time.time() - page_start
                all_pages.append({
                    "page": page_num,
                    "image_path": self._relative_path(image_path, pdf_output),
                    "has_text_layer": page_info["has_text_layer"],
                    "rotation_applied": orientation_result["rotation_applied"],
                    "skew_angle": orientation_result["skew_angle"],
                    "block_count": len(page_blocks),
                    "processing_time_seconds": round(page_elapsed, 2),
                    "blocks": page_blocks,
                    "error": None,
                })

                log.debug("  Page %d done in %.1f s — %d blocks",
                          page_num, page_elapsed, len(page_blocks))

            except Exception:
                page_elapsed = time.time() - page_start
                log.exception("  Page %d failed after %.1f s — skipping",
                              page_num, page_elapsed)
                all_pages.append({
                    "page": page_num,
                    "image_path": self._relative_path(image_path, pdf_output),
                    "has_text_layer": page_info["has_text_layer"],
                    "rotation_applied": 0,
                    "skew_angle": 0.0,
                    "block_count": 0,
                    "processing_time_seconds": round(page_elapsed, 2),
                    "blocks": [],
                    "error": "Page processing failed — see pipeline.log",
                })
                continue

            # ── Checkpoint: write partial result after each page ─────────────
            save_json(all_pages, pdf_output / "pages_checkpoint.json")

        # ── Assemble final result ────────────────────────────────────────
        pdf_elapsed = time.time() - pdf_start
        result = {
            "source_pdf": pdf_path.name,
            "source_folder": str(pdf_path.parent),
            "page_count": manifest["page_count"],
            "processing_time_seconds": round(pdf_elapsed, 2),
            "pages": all_pages,
        }

        # ── Save outputs ─────────────────────────────────────────────────
        save_json(result, pdf_output / "result.json")

        if self.save_intermediates:
            save_json(all_ocr_raw, pdf_output / "ocr_raw.json")
            save_json(all_layout_raw, pdf_output / "layout_raw.json")

        # Save a flat blocks file for easy analysis
        flat_blocks = []
        for page in all_pages:
            for block in page["blocks"]:
                flat_blocks.append({
                    "page": page["page"],
                    **block,
                })
        save_json(flat_blocks, pdf_output / "blocks.json")

        log.info("═" * 60)
        log.info("Done: %s — %d pages, %.1f sec",
                 pdf_path.name, manifest["page_count"], pdf_elapsed)
        log.info("Output: %s", pdf_output / "result.json")
        log.info("═" * 60)

        return result

    @staticmethod
    def _relative_path(path: str | Path, base: str | Path) -> str:
        """Try to make *path* relative to *base*; fall back to str(path)."""
        try:
            return str(Path(path).relative_to(base))
        except ValueError:
            return str(path)

    def process_all(self, input_dir: str | Path | None = None) -> list[dict]:
        """
        Process all PDFs in the input directory.

        Parameters
        ----------
        input_dir : str | Path | None
            Override the input directory from config.

        Returns
        -------
        list[dict]
            List of result dicts, one per PDF.
        """
        input_dir = Path(input_dir) if input_dir else self.input_dir
        pdfs = find_pdfs(input_dir)

        if not pdfs:
            log.warning("No PDFs found in %s", input_dir)
            return []

        results = []
        total_start = time.time()

        for i, pdf_path in enumerate(pdfs, 1):
            log.info("\n╔══ PDF %d/%d ══╗", i, len(pdfs))
            try:
                result = self.process_pdf(pdf_path)
                results.append(result)
            except Exception:
                log.exception("Failed to process %s", pdf_path)

        total_elapsed = time.time() - total_start
        log.info("\n✓ Processed %d/%d PDFs in %.1f sec",
                 len(results), len(pdfs), total_elapsed)

        # Save summary manifest
        summary = {
            "total_pdfs": len(pdfs),
            "successful": len(results),
            "failed": len(pdfs) - len(results),
            "total_time_seconds": round(total_elapsed, 2),
            "pdfs": [
                {
                    "source_pdf": r["source_pdf"],
                    "page_count": r["page_count"],
                    "time_seconds": r["processing_time_seconds"],
                }
                for r in results
            ],
        }
        save_json(summary, self.output_dir / "processing_summary.json")

        return results
