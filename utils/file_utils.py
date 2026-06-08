"""
file_utils.py — File-system helpers for the Railway Document AI pipeline.
"""

from pathlib import Path
from typing import Any

import yaml

from utils.logger import get_logger

log = get_logger(__name__)


def find_pdfs(directory: str | Path) -> list[Path]:
    """Recursively find all PDF files under *directory*, sorted by name."""
    directory = Path(directory)
    if not directory.is_dir():
        log.error("Input directory does not exist: %s", directory)
        return []
    pdfs = sorted(directory.rglob("*.pdf"))
    log.info("Found %d PDF(s) in %s", len(pdfs), directory)
    return pdfs


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it doesn't exist.  Returns the Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_filename(name: str) -> str:
    """
    Sanitise *name* for use as a file or directory name.

    Replaces unsafe characters with underscores and strips leading/trailing
    whitespace and dots.
    """
    import re
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = name.strip(". ")
    return name or "unnamed"


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load a YAML configuration file and return it as a dict."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    log.debug("Loaded config from %s", path)
    return cfg
