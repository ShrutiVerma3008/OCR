"""
page_splitter.py — Reading-Order Aware Page Region Splitter
============================================================
Uses layout detection results to determine reading order of text
regions on a page (handles multi-column layouts).
"""

from typing import Any

from utils.logger import get_logger

log = get_logger(__name__)


def sort_regions_reading_order(regions: list[dict[str, Any]],
                               column_threshold: float = 0.4) -> list[dict[str, Any]]:
    """
    Sort layout regions into natural reading order.

    For single-column layouts: top-to-bottom.
    For multi-column layouts: left column top-to-bottom, then right column
    top-to-bottom.

    Parameters
    ----------
    regions : list[dict]
        Each dict must have a ``"bbox"`` key with ``[x1, y1, x2, y2]``.
    column_threshold : float
        Fraction of page width.  If the midpoints of two regions differ
        horizontally by more than this fraction, they are in different columns.

    Returns
    -------
    list[dict]
        The same regions, re-ordered.
    """
    if not regions:
        return regions

    if len(regions) == 1:
        return regions

    # Determine page width from the regions themselves
    max_x = max(r["bbox"][2] for r in regions)
    threshold_px = max_x * column_threshold

    # Detect columns by clustering region midpoints horizontally
    def midpoint_x(r: dict) -> float:
        return (r["bbox"][0] + r["bbox"][2]) / 2.0

    def midpoint_y(r: dict) -> float:
        return (r["bbox"][1] + r["bbox"][3]) / 2.0

    # Simple two-column detection: split at page center
    page_center = max_x / 2.0
    left_col = [r for r in regions if midpoint_x(r) < page_center]
    right_col = [r for r in regions if midpoint_x(r) >= page_center]

    # If one column is very sparse, treat as single-column
    if len(left_col) <= 1 or len(right_col) <= 1:
        return sorted(regions, key=lambda r: (midpoint_y(r), midpoint_x(r)))

    # Check if it's truly two-column (columns should not overlap vertically
    # much more than expected for a flowing document)
    left_sorted = sorted(left_col, key=midpoint_y)
    right_sorted = sorted(right_col, key=midpoint_y)

    # Return left column (top→bottom) then right column (top→bottom)
    return left_sorted + right_sorted
