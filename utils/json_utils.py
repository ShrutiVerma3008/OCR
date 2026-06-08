"""
json_utils.py — Robust JSON helpers for the Railway Document AI pipeline.

Handles LLM output that may be wrapped in markdown fences, contain trailing
commas, or include preamble text before/after the JSON object.
"""

import json
import re
from pathlib import Path
from typing import Any

from utils.logger import get_logger

log = get_logger(__name__)


def safe_json_parse(text: str) -> dict | None:
    """
    Extract and parse a JSON object from *text*.

    Tries, in order:
    1. Direct ``json.loads``
    2. Strip markdown code fences (```json ... ```)
    3. Find first ``{`` … last ``}`` substring
    4. Remove trailing commas before ``}`` or ``]``

    Returns the parsed dict, or ``None`` if all attempts fail.
    """
    if not text or not text.strip():
        return None

    # 1 — direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 2 — strip markdown fences
    stripped = re.sub(r"```(?:json)?\s*", "", text)
    stripped = stripped.strip("`").strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass

    # 3 — extract first { … last }
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last > first:
        candidate = stripped[first : last + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            # 4 — remove trailing commas
            cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
            try:
                return json.loads(cleaned)
            except json.JSONDecodeError:
                pass

    log.warning("Failed to parse JSON from LLM output (length=%d)", len(text))
    log.debug("Raw text that failed JSON parse:\n%s", text[:500])
    return None


def save_json(data: Any, path: str | Path, indent: int = 2) -> Path:
    """Write *data* as pretty-printed JSON with UTF-8 encoding."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=indent, ensure_ascii=False, default=str)
    log.debug("Saved JSON → %s (%d bytes)", path, path.stat().st_size)
    return path


def load_json(path: str | Path) -> Any:
    """Load a JSON file and return the parsed object."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)
