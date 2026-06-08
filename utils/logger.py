"""
logger.py — Structured logging for the Railway Document AI pipeline.

Provides a configured logger that writes to both console (colored) and
a rotating log file.  Every module should use:

    from utils.logger import get_logger
    log = get_logger(__name__)
"""

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# ── ANSI colours (console only) ─────────────────────────────────────────────
_COLOURS = {
    "DEBUG":    "\033[36m",   # cyan
    "INFO":     "\033[32m",   # green
    "WARNING":  "\033[33m",   # yellow
    "ERROR":    "\033[31m",   # red
    "CRITICAL": "\033[41m",   # red background
}
_RESET = "\033[0m"

_LOG_DIR: Path | None = None
_INITIALISED = False


class _ColouredFormatter(logging.Formatter):
    """Adds ANSI colour codes to console log output."""

    def format(self, record: logging.LogRecord) -> str:
        colour = _COLOURS.get(record.levelname, "")
        record.levelname = f"{colour}{record.levelname:<8}{_RESET}"
        return super().format(record)


def init_logging(log_dir: str | Path = "./logs", level: int = logging.DEBUG) -> None:
    """
    Initialise the root logger once.

    Call this early in the application entry-point (``run_pipeline.py``).
    Subsequent calls are no-ops.
    """
    global _LOG_DIR, _INITIALISED
    if _INITIALISED:
        return

    _LOG_DIR = Path(log_dir)
    _LOG_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    root.setLevel(level)

    # ── Console handler ─────────────────────────────────────────────────
    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.INFO)
    console.setFormatter(
        _ColouredFormatter("%(asctime)s │ %(levelname)s │ %(name)s │ %(message)s",
                           datefmt="%H:%M:%S")
    )
    root.addHandler(console)

    # ── File handler (rotating, 50 MB × 5 backups) ──────────────────────
    log_file = _LOG_DIR / "pipeline.log"
    fh = RotatingFileHandler(log_file, maxBytes=50_000_000, backupCount=5,
                             encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s"
        )
    )
    root.addHandler(fh)

    _INITIALISED = True
    root.debug("Logging initialised → %s", log_file)


def get_logger(name: str) -> logging.Logger:
    """Return a child logger.  Safe to call before ``init_logging``."""
    return logging.getLogger(name)
