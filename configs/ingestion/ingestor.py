"""
ingestor.py — PDF Ingestion Module
====================================
Converts PDF files into per-page PNG images using PyMuPDF.

Detects whether each page has an existing text layer (digital PDF)
or is purely a scanned image.  All processing is fully offline.
"""

from pathlib import Path
from typing import Any

import pymupdf  # PyMuPDF

from utils.logger import get_logger
from utils.file_utils import ensure_dir, safe_filename

log = get_logger(__name__)


class PDFIngestor:
    """
    Burst PDF files into per-page PNG images.

    Parameters
    ----------
    output_dir : str | Path
        Root output directory.  Per-PDF sub-folders are created automatically.
    dpi : int
        Render resolution.  300 is good for OCR.
    """

    def __init__(self, output_dir: str | Path = "./output", dpi: int = 300):
        self.output_dir = Path(output_dir)
        self.dpi = dpi

    # ── Public API ──────────────────────────────────────────────────────────

    def ingest(self, pdf_path: str | Path) -> dict[str, Any]:
        """
        Process a single PDF file.

        Returns a manifest dict::

            {
                "source_pdf": "report_001.pdf",
                "source_folder": "/path/to/input_pdfs",
                "page_count": 42,
                "pages": [
                    {
                        "page_num": 1,
                        "image_path": "output/report_001/pages/page_0001.png",
                        "has_text_layer": false,
                        "width": 2480,
                        "height": 3508
                    },
                    ...
                ]
            }
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        stem = safe_filename(pdf_path.stem)
        pdf_output = ensure_dir(self.output_dir / stem / "pages")

        log.info("Ingesting %s (%d DPI) → %s", pdf_path.name, self.dpi, pdf_output)

        doc = pymupdf.open(str(pdf_path))
        pages: list[dict[str, Any]] = []

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            page_num = page_idx + 1

            # Detect text layer
            text = page.get_text("text").strip()
            has_text_layer = len(text) > 20  # Meaningful text, not just whitespace

            # Render to PNG
            pix = page.get_pixmap(dpi=self.dpi)
            img_name = f"page_{page_num:04d}.png"
            img_path = pdf_output / img_name
            pix.save(str(img_path))

            pages.append({
                "page_num": page_num,
                "image_path": str(img_path),
                "has_text_layer": has_text_layer,
                "width": pix.width,
                "height": pix.height,
            })

            if page_num % 10 == 0 or page_num == len(doc):
                log.debug("  page %d/%d rendered", page_num, len(doc))

        doc.close()

        manifest = {
            "source_pdf": pdf_path.name,
            "source_folder": str(pdf_path.parent),
            "page_count": len(pages),
            "pages": pages,
        }

        log.info("Ingested %s → %d pages", pdf_path.name, len(pages))
        return manifest

    def ingest_batch(self, pdf_paths: list[Path]) -> list[dict[str, Any]]:
        """Ingest multiple PDFs sequentially.  Returns list of manifests."""
        manifests = []
        for i, pdf_path in enumerate(pdf_paths, 1):
            log.info("── PDF %d/%d ──", i, len(pdf_paths))
            try:
                manifest = self.ingest(pdf_path)
                manifests.append(manifest)
            except Exception:
                log.exception("Failed to ingest %s", pdf_path)
        return manifests
