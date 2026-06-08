#!/usr/bin/env python3
"""
run_reclassify.py — Fast Re-classification & Structured Extraction
===================================================================
Skips the slow PDF rendering and OCR steps. Reads already-saved
ocr_raw.json and layout_raw.json, builds smart column-aware blocks,
re-runs LLM classification, and runs the structured extractor.

Usage:
    python run_reclassify.py --pdf input_pdfs/SWR_MYS_31.12.2020.pdf
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.logger import init_logging, get_logger
from utils.file_utils import load_config, ensure_dir
from utils.json_utils import save_json
from ocr.block_builder import BlockBuilder
from classification.classifier import SectionClassifier
from extraction.extractor import StructuredExtractor

log = get_logger("run_reclassify")


def main() -> None:
    parser = argparse.ArgumentParser(description="Railway Doc AI — Fast Reclassify & Extract")
    parser.add_argument("--config", "-c", default="config.yaml")
    parser.add_argument("--pdf", "-p", required=True,
                        help="Path to the PDF file (e.g. input_pdfs/SWR_MYS_31.12.2020.pdf)")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    init_logging(log_dir=config["paths"]["log_dir"])

    # ── Pre-flight: verify Ollama is reachable ────────────────────────────
    import urllib.request, urllib.error
    ollama_host = config.get("classification", {}).get("ollama_host", "http://localhost:11434")
    try:
        urllib.request.urlopen(f"{ollama_host}/api/tags", timeout=3)
        log.info("Ollama reachable at %s", ollama_host)
    except Exception:
        log.error(
            "Cannot reach Ollama at %s.\n"
            "  Start it first:  ollama serve &\n"
            "  Then re-run:     python run_reclassify.py --pdf %s",
            ollama_host, args.pdf,
        )
        sys.exit(1)

    pdf_path = Path(args.pdf)
    stem = pdf_path.stem
    output_dir = Path(config["paths"]["output_dir"]) / stem

    ocr_raw_path = output_dir / "ocr_raw.json"
    layout_raw_path = output_dir / "layout_raw.json"

    if not ocr_raw_path.exists():
        log.error("Stale OCR intermediates not found at: %s", ocr_raw_path)
        log.error("Please run the full pipeline once first to generate OCR data.")
        sys.exit(1)

    import json
    log.info("Loading existing OCR data: %s", ocr_raw_path)
    with open(ocr_raw_path, encoding="utf-8") as f:
        all_ocr_raw = json.load(f)

    all_layout_raw = []
    if layout_raw_path.exists():
        log.info("Loading existing Layout data: %s", layout_raw_path)
        with open(layout_raw_path, encoding="utf-8") as f:
            all_layout_raw = json.load(f)

    # ── Initialise only the Block Builder and LLM parts ───────────────────
    log.info("Initialising Block Builder, Classifier, and Extractor...")
    block_builder = BlockBuilder()
    classifier = SectionClassifier(config["classification"])
    extractor = StructuredExtractor(config["classification"])

    start_time = time.time()
    all_pages = []

    # Map raw layout regions by page for fast lookup
    layout_by_page = {item["page"]: item["regions"] for item in all_layout_raw}

    for page_item in all_ocr_raw:
        page_num = page_item["page"]
        ocr_lines = page_item["lines"]
        layout_regions = layout_by_page.get(page_num, [])

        log.info("── Re-processing Page %d ──", page_num)

        # ── 1. Re-build blocks using the new column-aware proximity ──────────
        blocks = block_builder.build_blocks(page_num, ocr_lines, layout_regions)

        # ── 2. Re-classify using updated prompts ─────────────────────────────
        log.info("   Classifying %d blocks...", len(blocks))
        classified = classifier.classify_blocks(blocks)

        # Assemble page blocks
        page_blocks = []
        for cls_block in classified:
            page_blocks.append({
                "block_id": cls_block.block_id,
                "text": cls_block.text,
                "bbox": next(
                    (b["bbox"] for b in blocks if b["block_id"] == cls_block.block_id),
                    None
                ),
                "layout_label": next(
                    (b["layout_label"] for b in blocks if b["block_id"] == cls_block.block_id),
                    "Unknown"
                ),
                "ocr_confidence": next(
                    (b["ocr_confidence"] for b in blocks if b["block_id"] == cls_block.block_id),
                    0.0
                ),
                "classification": cls_block.classification.model_dump(),
            })

        all_pages.append({
            "page": page_num,
            "image_path": f"pages/page_{page_num:04d}.png",
            "has_text_layer": False,
            "rotation_applied": 0,
            "skew_angle": 0.0,
            "block_count": len(page_blocks),
            "processing_time_seconds": 0.0,
            "blocks": page_blocks,
            "error": None,
        })

    # ── Save updated result.json and blocks.json ─────────────────────────
    elapsed = time.time() - start_time
    result = {
        "source_pdf": pdf_path.name,
        "source_folder": str(pdf_path.parent),
        "page_count": len(all_pages),
        "processing_time_seconds": round(elapsed, 2),
        "pages": all_pages,
    }

    save_json(result, output_dir / "result.json")

    # Flat blocks
    flat_blocks = []
    for page in all_pages:
        for block in page["blocks"]:
            flat_blocks.append({"page": page["page"], **block})
    save_json(flat_blocks, output_dir / "blocks.json")

    log.info("✓ Re-classification complete! Saved to %s", output_dir / "result.json")

    # ── 3. Run Structured Extractor to output clean extracted.json ──────────
    log.info("Running Structured Data Extractor...")
    extractor.extract_from_result(output_dir / "result.json")
    log.info("✓ Structured extraction complete! Output saved to: %s", output_dir / "extracted.json")


if __name__ == "__main__":
    main()
