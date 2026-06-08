#!/usr/bin/env python3
"""
run_extraction.py — Multi-Pass Structured Extraction Runner
============================================================

Usage:
    # Extract from a specific result.json:
    python run_extraction.py --result output/SWR_MYS_31.12.2020/result.json

    # Extract from ALL result.json files in the output directory:
    python run_extraction.py --all

    # Show the extraction strategy and exit:
    python run_extraction.py --strategy

Output is saved as  output/<report>/extracted.json
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.logger import init_logging, get_logger
from utils.file_utils import load_config

log = get_logger("run_extraction")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Railway Doc AI — Multi-Pass Structured Extractor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_extraction.py --result output/SWR_MYS_31.12.2020/result.json
  python run_extraction.py --all --output-dir output/
  python run_extraction.py --strategy
""",
    )
    parser.add_argument("--config",     "-c", default="config.yaml",
                        help="Path to config.yaml (default: config.yaml)")
    parser.add_argument("--result",     "-r", default=None,
                        help="Path to a specific result.json file")
    parser.add_argument("--all",        "-a", action="store_true",
                        help="Process all result.json files in --output-dir")
    parser.add_argument("--output-dir", "-o", default="output",
                        help="Base output directory to scan when using --all")
    parser.add_argument("--strategy",   "-s", action="store_true",
                        help="Print the 5-step extraction strategy and exit")
    parser.add_argument("--verbose",    "-v", action="store_true",
                        help="Print extraction strategy before running")
    args = parser.parse_args()

    # ── Print strategy and exit ──────────────────────────────────────
    if args.strategy:
        from extraction.prompts import EXTRACTION_STRATEGY
        print(EXTRACTION_STRATEGY)
        sys.exit(0)

    # ── Setup ────────────────────────────────────────────────────────
    config = load_config(args.config)
    init_logging(log_dir=config["paths"]["log_dir"])

    if args.verbose:
        from extraction.prompts import EXTRACTION_STRATEGY
        log.info("Extraction strategy:\n%s", EXTRACTION_STRATEGY)

    # ── Pre-flight: verify Ollama is reachable ────────────────────────────
    import urllib.request
    ollama_host = config.get("classification", {}).get("ollama_host", "http://localhost:11434")
    try:
        urllib.request.urlopen(f"{ollama_host}/api/tags", timeout=3)
        log.info("Ollama reachable at %s", ollama_host)
    except Exception:
        log.error(
            "Cannot reach Ollama at %s.\n"
            "  Start it with:   ollama serve &\n"
            "  Then re-run:     python run_extraction.py --result %s",
            ollama_host,
            args.result or "<result.json path>",
        )
        sys.exit(1)

    from extraction.extractor import StructuredExtractor
    extractor = StructuredExtractor(config["classification"])

    # ── Single file ──────────────────────────────────────────────────
    if args.result:
        result_path = Path(args.result)
        if not result_path.exists():
            log.error("result.json not found: %s", result_path)
            sys.exit(1)
        out = extractor.extract_from_result(result_path)
        _print_summary(out)
        log.info("Done → %s", result_path.parent / "extracted.json")

    # ── Batch all ────────────────────────────────────────────────────
    elif args.all:
        base    = Path(args.output_dir)
        results = sorted(base.glob("*/result.json"))
        if not results:
            log.warning("No result.json files found under %s", base)
            sys.exit(0)
        log.info("Found %d result file(s) to extract", len(results))
        ok, fail = 0, 0
        for rp in results:
            log.info("── Extracting: %s", rp)
            try:
                extractor.extract_from_result(rp)
                ok += 1
            except Exception:
                log.exception("Failed: %s", rp)
                fail += 1
        log.info("Batch done — %d succeeded, %d failed", ok, fail)

    else:
        parser.print_help()
        sys.exit(1)


def _print_summary(out: dict) -> None:
    """Print a compact human-readable extraction summary to stdout."""
    ed = out.get("extracted_data", {})
    cv = out.get("cost_validation", {})
    sep = "─" * 56
    print(f"\n{sep}")
    print(f"  Report : {out.get('report_name', '?')}")
    print(sep)
    print(f"  Committee members  : {len(ed.get('committee_details', []))}")
    print(f"  Damage items       : {len(ed.get('damages', []))}")
    print(f"  Casualties         : {len(ed.get('casualties', []))}")
    print(f"  Findings           : {len(ed.get('findings_and_conclusions', []))}")
    print(f"  Recommendations    : {len(ed.get('recommendations', []))}")
    print(f"  System improvements: {len(ed.get('system_improvements', []))}")
    print(sep)
    print(f"  Cost validation    : {cv.get('status', 'n/a')}")
    if cv.get("line_item_sum"):
        print(f"    Line-item sum    : {cv['line_item_sum']}")
    if cv.get("reported_total"):
        print(f"    Reported total   : {cv['reported_total']}")
    if cv.get("note"):
        print(f"    Note             : {cv['note']}")
    print(sep + "\n")


if __name__ == "__main__":
    main()
