#!/usr/bin/env python3
"""
run_pipeline.py — CLI Entry Point for the Railway Document AI Pipeline
========================================================================

Usage:
    # Process all PDFs in the configured input directory:
    python run_pipeline.py

    # Process a single PDF:
    python run_pipeline.py --pdf ./input_pdfs/report_001.pdf

    # Override input/output directories:
    python run_pipeline.py --input ./my_pdfs --output ./my_output

    # Use a custom config:
    python run_pipeline.py --config my_config.yaml
"""

import argparse
import sys
from pathlib import Path

# Ensure the project root is on sys.path so relative imports work
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.logger import init_logging, get_logger
from utils.file_utils import load_config
from pipeline import Pipeline


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Railway Document AI — Offline Document Intelligence Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--pdf", "-p",
        default=None,
        help="Process a single PDF file instead of the full input directory.",
    )
    parser.add_argument(
        "--input", "-i",
        default=None,
        help="Override the input directory from config.",
    )
    parser.add_argument(
        "--output", "-o",
        default=None,
        help="Override the output directory from config.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose (DEBUG) console output.",
    )

    args = parser.parse_args()

    # ── Initialise logging ──────────────────────────────────────────────
    config = load_config(args.config)
    log_dir = config.get("paths", {}).get("log_dir", "./logs")

    import logging
    level = logging.DEBUG if args.verbose else logging.DEBUG
    init_logging(log_dir=log_dir, level=level)
    log = get_logger("run_pipeline")

    log.info("Railway Document AI Pipeline — Starting")
    log.info("Config: %s", args.config)

    # ── Override config paths if CLI args provided ──────────────────────
    if args.output:
        config["paths"]["output_dir"] = args.output
    if args.input:
        config["paths"]["input_dir"] = args.input

    # ── Build and run the pipeline ──────────────────────────────────────
    pipeline = Pipeline(config_path=args.config)

    if args.pdf:
        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            log.error("PDF not found: %s", pdf_path)
            sys.exit(1)
        result = pipeline.process_pdf(pdf_path)
        log.info("Result saved to: %s",
                 Path(config["paths"]["output_dir"]) / pdf_path.stem / "result.json")
    else:
        input_dir = args.input or config["paths"]["input_dir"]
        results = pipeline.process_all(input_dir)
        log.info("Processed %d PDF(s). Summary saved to: %s",
                 len(results),
                 Path(config["paths"]["output_dir"]) / "processing_summary.json")


if __name__ == "__main__":
    main()
