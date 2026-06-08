"""
block_builder.py — Semantic Block Construction
================================================
Merges individual OCR text lines into coherent semantic blocks
by combining them with layout-detection regions.

Each block gets a unique ID (``p{page}_b{index}``), aggregated text,
a bounding box, and a mean OCR confidence score.
"""

from typing import Any

from ingestion.page_splitter import sort_regions_reading_order
from utils.logger import get_logger

log = get_logger(__name__)


class BlockBuilder:
    """
    Build semantic text blocks from OCR lines + layout regions.

    Strategy:
    1. If layout regions are available, assign each OCR line to its
       containing layout region (by bbox overlap).
    2. Lines not inside any region form their own single-line blocks.
    3. Within each region, lines are sorted top-to-bottom and
       concatenated into a single block.
    4. If NO layout regions are available (model not loaded), fall back
       to proximity-based grouping of OCR lines.
    """

    def build_blocks(self,
                     page_num: int,
                     ocr_lines: list[dict[str, Any]],
                     layout_regions: list[dict[str, Any]],
                     ) -> list[dict[str, Any]]:
        """
        Build blocks for a single page.

        Parameters
        ----------
        page_num : int
            1-based page number.
        ocr_lines : list[dict]
            Output from ``PaddleOCREngine.ocr_page()``.
        layout_regions : list[dict]
            Output from ``LayoutParser.detect_layout()``.

        Returns
        -------
        list[dict]
            List of blocks, each containing::

                {
                    "block_id": "p1_b1",
                    "text": "...",
                    "bbox": [x1, y1, x2, y2],
                    "layout_label": "Plain Text",
                    "ocr_confidence": 0.91,
                    "page": 1,
                    "line_count": 5,
                }
        """
        if not ocr_lines:
            return []

        if layout_regions:
            blocks = self._build_with_layout(page_num, ocr_lines, layout_regions)
        else:
            blocks = self._build_by_proximity(page_num, ocr_lines)

        log.debug("Page %d: built %d blocks from %d OCR lines and %d regions",
                  page_num, len(blocks), len(ocr_lines), len(layout_regions))
        return blocks

    # ── Layout-guided block building ────────────────────────────────────────

    def _build_with_layout(self,
                           page_num: int,
                           ocr_lines: list[dict],
                           regions: list[dict]) -> list[dict]:
        """Assign OCR lines to layout regions and build blocks."""

        # Map each OCR line to its best-matching region
        region_lines: dict[int, list[dict]] = {i: [] for i in range(len(regions))}
        orphan_lines: list[dict] = []

        for line in ocr_lines:
            line_rect = self._quad_to_rect(line["bbox"])
            best_region = -1
            best_overlap = 0.0

            for i, region in enumerate(regions):
                overlap = self._overlap_area(line_rect, region["bbox"])
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_region = i

            # Require at least 30% of the line area to be inside the region
            line_area = ((line_rect[2] - line_rect[0]) *
                         (line_rect[3] - line_rect[1]))
            if best_region >= 0 and line_area > 0 and best_overlap / line_area > 0.3:
                region_lines[best_region].append(line)
            else:
                orphan_lines.append(line)

        # Build a block per non-empty region
        blocks = []
        block_idx = 1

        # Sort regions in reading order
        sorted_regions = sort_regions_reading_order(regions)
        # Build index map from original to sorted
        sorted_indices = []
        for sr in sorted_regions:
            for i, r in enumerate(regions):
                if r is sr:
                    sorted_indices.append(i)
                    break

        for region_idx in sorted_indices:
            lines = region_lines[region_idx]
            if not lines:
                continue

            region = regions[region_idx]

            # Sort lines top-to-bottom within the region
            lines.sort(key=lambda l: self._quad_to_rect(l["bbox"])[1])

            text = " ".join(l["text"] for l in lines)
            confidences = [l["confidence"] for l in lines]
            mean_conf = sum(confidences) / len(confidences)

            blocks.append({
                "block_id": f"p{page_num}_b{block_idx}",
                "text": text,
                "bbox": region["bbox"],
                "layout_label": region["label"],
                "ocr_confidence": round(mean_conf, 4),
                "page": page_num,
                "line_count": len(lines),
            })
            block_idx += 1

        # Build blocks for orphan lines — group by proximity instead of
        # making one block per line (avoids tiny word-level fragments)
        if orphan_lines:
            orphan_blocks = self._build_by_proximity(page_num, orphan_lines)
            for ob in orphan_blocks:
                ob["block_id"] = f"p{page_num}_b{block_idx}"
                ob["layout_label"] = "Unknown"
                blocks.append(ob)
                block_idx += 1

        return blocks

    # ── Proximity-based fallback ────────────────────────────────────────────

    def _build_by_proximity(self,
                            page_num: int,
                            ocr_lines: list[dict],
                            vertical_gap_threshold: float = 20.0,
                            ) -> list[dict]:
        """
        Group OCR lines into blocks using a two-pass column-aware algorithm.

        Pass 1 — Column binning:
            Detect horizontal column bands.  Lines whose X-centres fall in
            the same column band AND whose vertical gap is small enough are
            merged into one block.

        Pass 2 — Fragment absorption:
            Blocks shorter than ``MIN_WORDS`` words are merged into the
            spatially closest neighbour (measured by bbox centre distance).
        """
        MIN_WORDS = 3          # blocks with fewer words get merged away

        if not ocr_lines:
            return []

        # ── 1. Sort lines in reading order (top→bottom, left→right) ────────
        rects = {id(l): self._quad_to_rect(l["bbox"]) for l in ocr_lines}
        lines = sorted(ocr_lines, key=lambda l: (rects[id(l)][1], rects[id(l)][0]))

        # ── 2. Estimate page width for column detection ─────────────────────
        all_x2 = [rects[id(l)][2] for l in lines]
        page_width = max(all_x2) if all_x2 else 2480

        # ── 3. Determine column bands (naive split at natural x gaps) ───────
        x_centres = sorted([(rects[id(l)][0] + rects[id(l)][2]) / 2 for l in lines])
        col_boundaries = self._detect_column_splits(x_centres, page_width)

        def col_id(line: dict) -> int:
            cx = (rects[id(line)][0] + rects[id(line)][2]) / 2
            for i, boundary in enumerate(col_boundaries):
                if cx < boundary:
                    return i
            return len(col_boundaries)

        # ── 4. Group within same column + vertical proximity ────────────────
        raw_blocks: list[list[dict]] = []
        current_group: list[dict] = [lines[0]]
        current_col = col_id(lines[0])

        for line in lines[1:]:
            prev_rect = rects[id(current_group[-1])]
            curr_rect = rects[id(line)]
            this_col  = col_id(line)

            # Vertical gap between bottom of last line and top of this line
            v_gap = curr_rect[1] - prev_rect[3]
            # Line height (use previous line's height as reference)
            line_h = max(prev_rect[3] - prev_rect[1], 1)

            same_column   = (this_col == current_col)
            close_vertically = v_gap < max(vertical_gap_threshold, line_h * 0.8)

            if same_column and close_vertically:
                current_group.append(line)
            else:
                raw_blocks.append(current_group)
                current_group = [line]
                current_col   = this_col

        raw_blocks.append(current_group)

        # ── 5. Convert groups → block dicts ────────────────────────────────
        block_idx = 1
        blocks: list[dict] = []
        for group in raw_blocks:
            blocks.append(self._group_to_block(page_num, block_idx, group))
            block_idx += 1

        # ── 6. Absorb tiny fragments into nearest neighbour ─────────────────
        blocks = self._absorb_fragments(blocks, min_words=MIN_WORDS)

        # Re-number after merge
        for i, b in enumerate(blocks, 1):
            b["block_id"] = f"p{page_num}_b{i}"

        return blocks

    # ── Column detection helper ─────────────────────────────────────────────

    @staticmethod
    def _detect_column_splits(x_centres: list[float],
                               page_width: float,
                               min_gap_ratio: float = 0.08,
                               ) -> list[float]:
        """
        Return X-coordinates that act as column separators.
        Looks for gaps between x-centres larger than min_gap_ratio * page_width.
        """
        if not x_centres:
            return [page_width]

        boundaries: list[float] = []
        min_gap = page_width * min_gap_ratio
        for i in range(1, len(x_centres)):
            gap = x_centres[i] - x_centres[i - 1]
            if gap > min_gap:
                boundaries.append((x_centres[i - 1] + x_centres[i]) / 2)

        return boundaries if boundaries else [page_width]

    # ── Fragment absorption ─────────────────────────────────────────────────

    @staticmethod
    def _absorb_fragments(blocks: list[dict], min_words: int = 3) -> list[dict]:
        """
        Merge tiny blocks (< min_words words) into their nearest neighbour.
        Repeats until stable.
        """
        def centre(b: dict):
            bb = b["bbox"]
            return ((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)

        def dist(a: dict, b: dict) -> float:
            ax, ay = centre(a)
            bx, by = centre(b)
            return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5

        def word_count(b: dict) -> int:
            return len(b["text"].split())

        changed = True
        while changed:
            changed = False
            survivors: list[dict] = []
            absorbed = set()

            for i, blk in enumerate(blocks):
                if i in absorbed:
                    continue
                if word_count(blk) < min_words and len(blocks) > 1:
                    # Find nearest block that isn't already absorbed
                    best_j, best_d = -1, float("inf")
                    for j, other in enumerate(blocks):
                        if j == i or j in absorbed:
                            continue
                        d = dist(blk, other)
                        if d < best_d:
                            best_d, best_j = d, j
                    if best_j >= 0:
                        # Merge into neighbour
                        neighbour = blocks[best_j]
                        merged_text = (neighbour["text"] + " " + blk["text"]).strip()
                        bbs = [neighbour["bbox"], blk["bbox"]]
                        merged_bbox = [
                            min(b[0] for b in bbs), min(b[1] for b in bbs),
                            max(b[2] for b in bbs), max(b[3] for b in bbs),
                        ]
                        n_lines = neighbour.get("line_count", 1) + blk.get("line_count", 1)
                        # Weighted confidence
                        nc = neighbour["ocr_confidence"] * neighbour.get("line_count", 1)
                        bc = blk["ocr_confidence"] * blk.get("line_count", 1)
                        merged_conf = round((nc + bc) / n_lines, 4)

                        blocks[best_j] = {
                            **neighbour,
                            "text":           merged_text,
                            "bbox":           merged_bbox,
                            "ocr_confidence": merged_conf,
                            "line_count":     n_lines,
                        }
                        absorbed.add(i)
                        changed = True
                        continue
                survivors.append(blk)

            if changed:
                blocks = [b for i, b in enumerate(blocks) if i not in absorbed]

        return blocks

    def _group_to_block(self,
                        page_num: int,
                        block_idx: int,
                        lines: list[dict]) -> dict:
        """Convert a group of OCR lines into a block dict."""
        rects = [self._quad_to_rect(l["bbox"]) for l in lines]
        x1 = min(r[0] for r in rects)
        y1 = min(r[1] for r in rects)
        x2 = max(r[2] for r in rects)
        y2 = max(r[3] for r in rects)

        text = " ".join(l["text"] for l in lines)
        confidences = [l["confidence"] for l in lines]
        mean_conf = sum(confidences) / len(confidences)

        return {
            "block_id": f"p{page_num}_b{block_idx}",
            "text": text,
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            "layout_label": "Plain Text",
            "ocr_confidence": round(mean_conf, 4),
            "page": page_num,
            "line_count": len(lines),
        }

    # ── Geometry helpers ────────────────────────────────────────────────────

    @staticmethod
    def _quad_to_rect(quad: list) -> tuple[float, float, float, float]:
        """Convert 4-point quad to (x1, y1, x2, y2)."""
        xs = [p[0] for p in quad]
        ys = [p[1] for p in quad]
        return (min(xs), min(ys), max(xs), max(ys))

    @staticmethod
    def _overlap_area(rect_a: tuple, rect_b: list | tuple) -> float:
        """Compute intersection area of two (x1,y1,x2,y2) rectangles."""
        x1 = max(rect_a[0], rect_b[0])
        y1 = max(rect_a[1], rect_b[1])
        x2 = min(rect_a[2], rect_b[2])
        y2 = min(rect_a[3], rect_b[3])
        return max(0, x2 - x1) * max(0, y2 - y1)
