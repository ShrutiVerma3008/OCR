#!/usr/bin/env python3
"""
smoke_test.py — Quick module-by-module verification
=====================================================
Tests each pipeline component individually without requiring
Ollama to be running.
"""

import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.logger import init_logging, get_logger
init_logging(log_dir="./logs")
log = get_logger("smoke_test")


def test_ingestor():
    """Test PDF ingestion with a synthetic PDF."""
    import pymupdf

    # Create a synthetic 2-page PDF
    test_pdf = Path("./output/test_smoke.pdf")
    test_pdf.parent.mkdir(parents=True, exist_ok=True)

    doc = pymupdf.open()
    for i in range(2):
        page = doc.new_page(width=595, height=842)  # A4
        text = f"Railway Accident Investigation Report - Page {i+1}\n\n"
        text += "The train derailed at km 45.2 near station XYZ.\n"
        text += "Recommendation: Track inspection frequency should be increased.\n"
        text += "Committee: Commissioner of Railway Safety inquiry committee.\n"
        page.insert_text((50, 100), text, fontsize=12)
    doc.save(str(test_pdf))
    doc.close()
    log.info("Created synthetic PDF: %s", test_pdf)

    from ingestion.ingestor import PDFIngestor
    ingestor = PDFIngestor(output_dir="./output", dpi=150)  # Low DPI for speed
    manifest = ingestor.ingest(test_pdf)

    assert manifest["page_count"] == 2, f"Expected 2 pages, got {manifest['page_count']}"
    assert len(manifest["pages"]) == 2
    for p in manifest["pages"]:
        assert Path(p["image_path"]).exists(), f"Image not found: {p['image_path']}"

    log.info("✓ Ingestor: %d pages, images exist", manifest["page_count"])
    return manifest


def test_orientation(manifest):
    """Test orientation fixer."""
    from ingestion.orientation import OrientationFixer
    fixer = OrientationFixer()

    page = manifest["pages"][0]
    result = fixer.fix(page["image_path"])
    assert "rotation_applied" in result
    assert "skew_angle" in result
    log.info("✓ Orientation: rotation=%d°, skew=%.2f°",
             result["rotation_applied"], result["skew_angle"])
    return result


def test_preprocessing(manifest):
    """Test image preprocessing."""
    import cv2
    from preprocessing.enhance import preprocess_for_ocr

    page = manifest["pages"][0]
    img = cv2.imread(page["image_path"])
    assert img is not None, "Failed to read image"

    processed = preprocess_for_ocr(img, do_enhance=True, do_denoise=True)
    assert processed.shape == img.shape, "Shape changed after preprocessing"
    log.info("✓ Preprocessing: shape=%s", processed.shape)


def test_ocr(manifest):
    """Test PaddleOCR engine."""
    from ocr.paddle_engine import PaddleOCREngine
    from utils.file_utils import load_config

    config = load_config("config.yaml")
    # Use single-pass for speed
    config["ocr"]["dual_pass"] = False
    engine = PaddleOCREngine(config["ocr"])

    page = manifest["pages"][0]
    lines = engine.ocr_page(page["image_path"])

    assert len(lines) > 0, "No OCR lines detected"
    for line in lines:
        assert "text" in line
        assert "bbox" in line
        assert "confidence" in line

    log.info("✓ OCR: %d lines detected", len(lines))
    for line in lines[:5]:
        log.info("  %.2f | %s", line["confidence"], line["text"][:80])

    return lines


def test_block_builder(ocr_lines):
    """Test block building (without layout)."""
    from ocr.block_builder import BlockBuilder
    builder = BlockBuilder()

    blocks = builder.build_blocks(
        page_num=1,
        ocr_lines=ocr_lines,
        layout_regions=[],  # No layout — use proximity fallback
    )

    assert len(blocks) > 0, "No blocks built"
    for b in blocks:
        assert "block_id" in b
        assert "text" in b
        assert b["block_id"].startswith("p1_")

    log.info("✓ Block builder: %d blocks", len(blocks))
    for b in blocks:
        log.info("  %s | %s", b["block_id"], b["text"][:60])

    return blocks


def test_classifier_schemas():
    """Test classification schemas (no LLM needed)."""
    from classification.schemas import ClassificationResult, ClassifiedBlock

    result = ClassificationResult(
        category="recommendation",
        confidence=0.93,
        reason="Contains actionable railway safety directives.",
    )
    assert result.category == "recommendation"
    assert result.confidence == 0.93

    block = ClassifiedBlock(
        page=1,
        block_id="p1_b1",
        classification=result,
        text="Track inspection frequency should be increased.",
    )
    assert block.page == 1

    # Test JSON roundtrip
    j = block.model_dump()
    block2 = ClassifiedBlock(**j)
    assert block2.classification.category == "recommendation"

    log.info("✓ Classification schemas: validation + JSON roundtrip OK")


def test_json_utils():
    """Test robust JSON parsing."""
    from utils.json_utils import safe_json_parse

    # Direct JSON
    assert safe_json_parse('{"a": 1}') == {"a": 1}

    # Markdown fences
    assert safe_json_parse('```json\n{"a": 1}\n```') == {"a": 1}

    # Trailing comma
    assert safe_json_parse('{"a": 1,}') == {"a": 1}

    # Preamble text
    assert safe_json_parse('Here is the result:\n{"a": 1}\nDone.') == {"a": 1}

    # Empty
    assert safe_json_parse("") is None
    assert safe_json_parse("not json at all") is None

    log.info("✓ JSON utils: all parse cases pass")


def main():
    log.info("=" * 60)
    log.info("Railway Doc AI — Smoke Test")
    log.info("=" * 60)

    passed = 0
    failed = 0

    tests = [
        ("JSON utilities", lambda: test_json_utils()),
        ("Classification schemas", lambda: test_classifier_schemas()),
        ("PDF ingestor", lambda: test_ingestor()),
    ]

    manifest = None
    ocr_lines = None

    for name, fn in tests:
        try:
            result = fn()
            if name == "PDF ingestor":
                manifest = result
            passed += 1
        except Exception as e:
            log.error("✗ %s: %s", name, e)
            failed += 1

    if manifest:
        try:
            test_orientation(manifest)
            passed += 1
        except Exception as e:
            log.error("✗ Orientation: %s", e)
            failed += 1

        try:
            test_preprocessing(manifest)
            passed += 1
        except Exception as e:
            log.error("✗ Preprocessing: %s", e)
            failed += 1

        try:
            ocr_lines = test_ocr(manifest)
            passed += 1
        except Exception as e:
            log.error("✗ OCR: %s", e)
            failed += 1

        if ocr_lines:
            try:
                test_block_builder(ocr_lines)
                passed += 1
            except Exception as e:
                log.error("✗ Block builder: %s", e)
                failed += 1

    log.info("")
    log.info("=" * 60)
    if failed == 0:
        log.info("✓ All %d tests passed", passed)
    else:
        log.info("%d passed, %d failed", passed, failed)
    log.info("=" * 60)

    # Cleanup test PDF
    test_pdf = Path("./output/test_smoke.pdf")
    if test_pdf.exists():
        test_pdf.unlink()


if __name__ == "__main__":
    main()
