"""
extractor.py — Multi-Pass Structured Data Extractor
=====================================================
Implements the 5-step agent extraction strategy:

  Step 1 — Scan ALL blocks (not just correctly-classified ones)
  Step 2 — Detect cost tables by rupee-figure density
  Step 3 — Multi-pass: high-confidence labels → paragraph/unknown → merge
  Step 4 — Cross-validate cost totals vs. line-item sum
  Step 5 — Always output partial results with confidence flags

Output schema:
  committee_details        → [{name, designation, role, department}]
  damages                  → [{damage_item, description, estimated_loss, confidence}]
  recommendations          → [str]
  findings_and_conclusions → [str]
  casualties               → [{name, designation, nature, department, confidence}]
  system_improvements      → [str]
  cost_validation          → {line_item_sum, reported_total, status, note}
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Any

from utils.logger import get_logger
from utils.json_utils import safe_json_parse
from extraction.prompts import (
    SYSTEM_PROMPT               as _SYS,
    COMMITTEE_PROMPT            as _COMMITTEE_PROMPT,
    DAMAGES_AND_CASUALTIES_PROMPT as _DAMAGES_CASUALTIES_PROMPT,
    FINDINGS_PROMPT             as _FINDINGS_PROMPT,
    COST_OF_DAMAGES_PROMPT      as _COST_OF_DAMAGES_PROMPT,
    TABLE_RECONSTRUCTION_PROMPT as _TABLE_PROMPT,
    RECOMMENDATIONS_PROMPT      as _RECOMMENDATIONS_PROMPT,
    CASUALTIES_PROMPT           as _CASUALTIES_PROMPT,
)

log = get_logger(__name__)

# Categories whose blocks are directly useful for each extraction target
_PRIMARY_CATS = frozenset({
    "committee", "damages", "recommendation", "findings",
    "injuries", "witness", "evidence",
})

# Categories to scan in Pass 2 (may contain misclassified content)
_SECONDARY_CATS = frozenset({
    "table", "appendix", "paragraph", "unknown", "summary",
})

# Regex to detect rupee / financial figures
_RUPEE_RE = re.compile(
    r"(?:Rs\.?\s*|₹\s*)[\d,]+|[\d,]+\s*/-|[\d]+\s*(?:lakh|crore|lakhs|crores)",
    re.IGNORECASE,
)


class StructuredExtractor:
    """
    Extract structured data from classified pipeline output.

    Parameters
    ----------
    config : dict
        The ``classification`` section of config.yaml (reuses LLM settings).
    """

    def __init__(self, config: dict):
        self.model          = config.get("llm_model", "qwen2.5vl:latest")
        self.host           = config.get("ollama_host", "http://localhost:11434")
        self.temperature    = config.get("temperature", 0.1)
        self.max_tokens     = config.get("max_tokens", 1024)
        self.max_retries    = config.get("max_retries", 3)
        self._disable_think = "qwen3" in self.model.lower()
        self._client        = None
        self._init_client()

    def _init_client(self) -> None:
        try:
            import ollama
            self._client = ollama.Client(host=self.host)
            log.info("Extractor LLM ready — %s", self.model)
        except Exception:
            log.exception("Failed to init Ollama client for extractor")

    # ═══════════════════════════════════════════════════════════════════
    # Public API
    # ═══════════════════════════════════════════════════════════════════

    @staticmethod
    def _parse_inr(cost_str: str):
        import re
        if not cost_str:
            return None
        s = cost_str.lower().replace(",", "").replace("/-", "").strip()
        m = re.search(r'([\d.]+)\s*crore', s)
        if m:
            return int(float(m.group(1)) * 10_000_000 * 100)
        m = re.search(r'([\d.]+)\s*lakh', s)
        if m:
            return int(float(m.group(1)) * 100_000 * 100)
        m = re.search(r'(?:rs\.?\s*|₹\s*)([\d.]+)', s)
        if m:
            return int(float(m.group(1)) * 100)
        m = re.search(r'^([\d.]+)$', s.strip())
        if m:
            return int(float(m.group(1)) * 100)
        return None

    @staticmethod
    def _format_inr(paise: int) -> str:
        rupees = paise / 100
        if rupees >= 10_000_000:
            return f"Rs. {rupees/10_000_000:.2f} crores"
        elif rupees >= 100_000:
            return f"Rs. {rupees/100_000:.2f} lakhs"
        else:
            return f"Rs. {int(rupees):,}"

    def _derive_costs_from_damages(self, extracted: dict) -> dict:
        if extracted.get("cost_of_damages") and extracted["cost_of_damages"].get("line_items"):
            return extracted
        damages = extracted.get("damages", [])
        if not damages:
            return extracted
        line_items = []
        total_paise = 0
        parse_failed = False
        for d in damages:
            cost_str = d.get("estimated_cost", "not specified")
            if cost_str and cost_str.lower() != "not specified":
                line_items.append({
                    "item": d.get("item", "unknown"),
                    "cost": cost_str,
                    "note": d.get("source_type", "")
                })
                parsed = self._parse_inr(cost_str)
                if parsed:
                    total_paise += parsed
                else:
                    parse_failed = True
        if not line_items:
            return extracted
        if not parse_failed and total_paise > 0:
            total_str = self._format_inr(total_paise)
            validation_status = "computed_from_damage_items"
        else:
            total_str = None
            validation_status = "total_not_computable_ocr_noise"
        extracted["cost_of_damages"] = {
            "line_items": line_items,
            "total_estimated_loss": total_str,
            "total_source": "derived_from_damages_array",
            "currency_unit": "rupees",
            "cross_validation": {
                "status": validation_status,
                "note": "Costs derived from damages[] since no separate cost section found"
            }
        }
        return extracted

    def extract_from_result(
        self,
        result_json_path: str | Path,
        pdf_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Read a result.json file and produce the final structured report.

        Implements the 5-step multi-pass extraction strategy.
        Saves output as ``extracted.json`` next to ``result.json``.
        """
        result_path = Path(result_json_path)
        with open(result_path, encoding="utf-8") as f:
            result = json.load(f)

        pdf_name = result.get("source_pdf", result_path.parent.name)
        folder   = result.get("source_folder", "")
        doc_id   = pdf_id or str(uuid.uuid4())

        log.info("═" * 60)
        log.info("Multi-pass extraction: %s", pdf_name)
        log.info("═" * 60)

        # ── Step 1: Scan ALL blocks ──────────────────────────────────
        primary, secondary = self._collect_all_blocks(result)
        log.info(
            "Step 1 — blocks collected: %d primary, %d secondary",
            sum(len(v) for v in primary.values()),
            len(secondary),
        )

        # ── Step 2: Detect cost-table blocks in secondary ────────────
        cost_table_blocks, other_secondary = self._split_cost_tables(secondary)
        log.info(
            "Step 2 — cost-table blocks: %d | other secondary: %d",
            len(cost_table_blocks),
            len(other_secondary),
        )

        # ── Step 3: Multi-pass extraction ────────────────────────────
        extracted = self._blank_extracted()

        log.info("── Pass 1: high-confidence classified blocks ──")
        self._pass1_primary(primary, extracted)

        log.info("── Pass 2: secondary (paragraph / unknown / table) blocks ──")
        self._pass2_secondary(other_secondary, cost_table_blocks, extracted)

        log.info("── Pass 3: merge + deduplicate ──")
        self._pass3_merge(extracted)

        # ── Step 4: Cross-validate cost totals ──────────────────────
        log.info("── Step 4: derive costs + cross-validate ──")
        extracted = self._derive_costs_from_damages(extracted)
        extracted = self._cross_validate_costs(extracted)

        # ── Step 5: Ensure never-empty — apply confidence flags ──────
        log.info("── Step 5: confidence flags & partial-output guard ──")
        extracted = self._apply_confidence_flags(extracted)

        # ── Assemble and save ────────────────────────────────────────
        output = {
            "id":             doc_id,
            "folder_name":    folder,
            "report_name":    pdf_name,
            "extracted_data": extracted,
            "cost_validation": cost_validation,
        }

        out_path = result_path.parent / "extracted.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(output, f, ensure_ascii=False, indent=2)

        log.info("Saved extracted.json → %s", out_path)
        self._log_summary(extracted, cost_validation)
        return output

    # ═══════════════════════════════════════════════════════════════════
    # Step 1 — Block collection
    # ═══════════════════════════════════════════════════════════════════

    def _collect_all_blocks(
        self, result: dict
    ) -> tuple[dict[str, list[str]], list[dict]]:
        """
        Sweep every block in result.json.

        Returns
        -------
        primary   : dict[category → list[text]] for high-confidence cats
        secondary : list[{text, cat, page, block_id}] for everything else

        NOTE: 'irrelevant' blocks are intentionally routed to secondary.
        When Ollama is down during classification, every block falls back to
        'irrelevant'. Routing them to secondary ensures Pass 2 can still mine
        them for content rather than producing zero results.
        """
        primary: dict[str, list[str]] = {c: [] for c in _PRIMARY_CATS}
        secondary: list[dict] = []
        total_blocks = 0
        irrelevant_count = 0

        for page in result.get("pages", []):
            page_num = page.get("page", 0)
            for block in page.get("blocks", []):
                cat  = block.get("classification", {}).get("category", "irrelevant")
                text = block.get("text", "").strip()
                # Skip truly empty or very short noise (page numbers, stamps)
                if len(text) < 15:
                    continue
                total_blocks += 1
                if cat == "irrelevant":
                    irrelevant_count += 1

                if cat in _PRIMARY_CATS:
                    primary[cat].append(text)
                else:
                    # Includes 'irrelevant', 'table', 'paragraph', 'unknown', etc.
                    secondary.append({
                        "text":     text,
                        "cat":      cat,
                        "page":     page_num,
                        "block_id": block.get("block_id", ""),
                    })

        # Warn if classification clearly failed (Ollama was likely down)
        if total_blocks > 0 and irrelevant_count == total_blocks:
            log.warning(
                "ALL %d blocks are classified 'irrelevant' — Ollama was likely "
                "down during classification. Pass 2 will mine all blocks as "
                "secondary candidates.",
                total_blocks,
            )

        return primary, secondary

    # ═══════════════════════════════════════════════════════════════════
    # Step 2 — Cost table detection
    # ═══════════════════════════════════════════════════════════════════

    @staticmethod
    def _is_cost_block(text: str) -> bool:
        """
        Return True if the block looks like a cost table:
        3 or more rupee-style figures on separate lines.
        """
        lines_with_rupees = sum(
            1 for line in text.splitlines()
            if _RUPEE_RE.search(line)
        )
        return lines_with_rupees >= 2

    def _split_cost_tables(
        self, secondary: list[dict]
    ) -> tuple[list[dict], list[dict]]:
        """
        Partition secondary blocks into cost-table blocks and everything else.
        """
        cost_tables, others = [], []
        for blk in secondary:
            if self._is_cost_block(blk["text"]):
                cost_tables.append(blk)
            else:
                others.append(blk)
        return cost_tables, others

    # ═══════════════════════════════════════════════════════════════════
    # Step 3 — Multi-pass extraction
    # ═══════════════════════════════════════════════════════════════════

    def _pass1_primary(self, primary: dict[str, list[str]], extracted: dict) -> None:
        """Pass 1: extract from high-confidence classified blocks."""

        # Committee
        self._run_committee(primary.get("committee", []), extracted, confidence="high")

        # Damages + Casualties (combined for cross-referencing)
        dmg_texts = primary.get("damages", []) + primary.get("injuries", [])
        self._run_damages_casualties(dmg_texts, extracted, confidence="high")

        # Findings
        self._run_findings(primary.get("findings", []), extracted, confidence="high")

        # Recommendations
        self._run_recommendations(primary.get("recommendation", []), extracted)

    def _pass2_secondary(
        self,
        others: list[dict],
        cost_table_blocks: list[dict],
        extracted: dict,
    ) -> None:
        """
        Pass 2: mine secondary blocks for missed content.

        cost_table_blocks  → TABLE_RECONSTRUCTION_PROMPT → COST_OF_DAMAGES_PROMPT
        others             → DAMAGES_AND_CASUALTIES + FINDINGS prompts in batch
        """

        # 2a. Reconstruct and extract from cost-table blocks
        for blk in cost_table_blocks:
            log.info("  [cost-table] reconstructing block %s (page %s)",
                     blk["block_id"], blk["page"])
            rows_json = self._llm_extract(
                _TABLE_PROMPT.format(text=blk["text"])
            )
            if rows_json:
                rows_text = json.dumps(rows_json, ensure_ascii=False)
                cost_data = self._llm_extract_dict(
                    _COST_OF_DAMAGES_PROMPT.format(text=rows_text)
                )
                for item in (cost_data.get("line_items") or []):
                    extracted["damages"].append({
                        "damage_item":    item.get("item", ""),
                        "description":    item.get("note"),
                        "estimated_loss": item.get("cost"),
                        "confidence":     "low",
                        "_source":        "cost_table_pass2",
                    })
                total = cost_data.get("total_estimated_loss")
                if total:
                    extracted["_cost_totals_raw"].append(total)

        # 2b. Batch the remaining secondary blocks
        if not others:
            return

        # Group into ~3000-char chunks
        combined = "\n\n".join(b["text"] for b in others)
        chunks = self._chunk_text(combined, max_chars=3000)

        for i, chunk in enumerate(chunks, 1):
            log.info("  [pass2] secondary chunk %d/%d", i, len(chunks))

            # Look for damages/casualties in misclassified blocks
            dc = self._llm_extract_dict(
                _DAMAGES_CASUALTIES_PROMPT.format(text=chunk)
            )
            for d in (dc.get("damages") or []):
                item_name = d.get("item") or d.get("damage_item", "")
                if item_name:
                    extracted["damages"].append({
                        "damage_item":    item_name,
                        "description":    d.get("description"),
                        "estimated_loss": d.get("estimated_cost") or d.get("estimated_loss"),
                        "confidence":     "low",
                        "_source":        "secondary_pass2",
                    })
            for c in (dc.get("casualties") or []):
                if c.get("name") or c.get("designation"):
                    c["confidence"] = "low"
                    c["_source"]    = "secondary_pass2"
                    extracted["casualties"].append(c)

            # Look for findings in misclassified blocks
            fd = self._llm_extract_dict(
                _FINDINGS_PROMPT.format(text=chunk)
            )
            for f in (fd.get("findings") or []):
                text_val = f.get("text", "") if isinstance(f, dict) else str(f)
                if text_val and text_val not in extracted["findings_and_conclusions"]:
                    extracted["findings_and_conclusions"].append(text_val)

    def _pass3_merge(self, extracted: dict) -> None:
        """
        Pass 3: deduplicate damages and casualties.

        Deduplication key:
          damages    → normalised damage_item string
          casualties → (name, designation) tuple
        """
        # Deduplicate damages — prefer high-confidence over low
        seen_items: dict[str, int] = {}  # normalised_key → index in result list
        merged_damages: list[dict] = []
        for d in extracted["damages"]:
            key = re.sub(r"\s+", " ", (d.get("damage_item") or "").lower().strip())
            if not key:
                continue
            if key in seen_items:
                existing = merged_damages[seen_items[key]]
                # Upgrade confidence if new hit is high
                if d.get("confidence") == "high":
                    existing["confidence"] = "high"
                # Fill in missing cost
                if not existing.get("estimated_loss") and d.get("estimated_loss"):
                    existing["estimated_loss"] = d["estimated_loss"]
            else:
                seen_items[key] = len(merged_damages)
                merged_damages.append(d)
        extracted["damages"] = merged_damages
        log.info("  [merge] damages: %d unique items", len(merged_damages))

        # Deduplicate casualties — key = (name, designation)
        seen_cas: set[tuple] = set()
        merged_cas: list[dict] = []
        for c in extracted["casualties"]:
            key = (
                re.sub(r"\s+", " ", (c.get("name") or "unknown").lower().strip()),
                re.sub(r"\s+", " ", (c.get("designation") or "").lower().strip()),
            )
            if key not in seen_cas:
                seen_cas.add(key)
                merged_cas.append(c)
        extracted["casualties"] = merged_cas
        log.info("  [merge] casualties: %d unique persons", len(merged_cas))

    # ═══════════════════════════════════════════════════════════════════
    # Step 4 — Cross-validate cost totals
    # ═══════════════════════════════════════════════════════════════════

    def _cross_validate_costs(
        self, damages: list[dict], raw_cost_texts: list[str]
    ) -> dict:
        """
        Compare sum of extracted line-item costs against any reported grand total.
        Returns a validation dict attached to the output.
        """
        # Parse numeric value from cost strings like "Rs. 4,52,000" or "₹ 12 lakhs"
        def _parse_inr(s: str | None) -> float | None:
            if not s:
                return None
            s = s.lower()
            num_str = re.sub(r"[^\d.]", "", re.sub(r",", "", s))
            if not num_str:
                return None
            try:
                val = float(num_str)
            except ValueError:
                return None
            if "crore" in s or "cr" in s:
                val *= 1_00_00_000
            elif "lakh" in s or "lac" in s:
                val *= 1_00_000
            return val

        line_values = [_parse_inr(d.get("estimated_loss")) for d in damages]
        line_values = [v for v in line_values if v is not None]
        line_sum    = sum(line_values) if line_values else None

        # Find reported total from raw cost text blocks
        reported_total_raw: str | None = None
        if raw_cost_texts:
            combined = "\n\n".join(raw_cost_texts[:2])  # limit to 2 blocks
            cost_data = self._llm_extract_dict(
                _COST_OF_DAMAGES_PROMPT.format(text=combined[:3000])
            )
            reported_total_raw = cost_data.get("total_estimated_loss")
            # Also capture totals spotted in pass 2
            for t in self._get_pass2_totals_from_extracted(damages):
                if not reported_total_raw:
                    reported_total_raw = t

        reported_val = _parse_inr(reported_total_raw)

        # Compare
        if line_sum is None and reported_val is None:
            status = "no_cost_data"
            note   = "No cost figures found in any block."
        elif line_sum is None:
            status = "total_only"
            note   = "Grand total found but no line items to validate against."
        elif reported_val is None:
            status = "line_items_only"
            note   = "Line items summed but no grand total found to compare."
        else:
            diff_pct = abs(line_sum - reported_val) / max(reported_val, 1) * 100
            if diff_pct <= 5:
                status = "match"
                note   = f"Line items sum (₹{line_sum:,.0f}) matches reported total within 5%."
            else:
                status = "mismatch_possible_ocr_loss"
                note   = (
                    f"Line items sum ₹{line_sum:,.0f} vs reported ₹{reported_val:,.0f} "
                    f"({diff_pct:.1f}% diff). Possible OCR loss of some line items."
                )

        log.info("  [cost-validation] %s — %s", status, note)
        return {
            "line_item_sum":    f"₹{line_sum:,.0f}" if line_sum is not None else None,
            "reported_total":   reported_total_raw,
            "status":           status,
            "note":             note,
        }

    @staticmethod
    def _get_pass2_totals_from_extracted(damages: list[dict]) -> list[str]:
        """Pull any _cost_totals_raw that were stashed during pass 2."""
        # (stored on the extracted dict temporarily; cleaned up in merge)
        return []

    # ═══════════════════════════════════════════════════════════════════
    # Step 5 — Confidence flags & partial-output guard
    # ═══════════════════════════════════════════════════════════════════

    def _apply_confidence_flags(self, extracted: dict) -> None:
        """
        Ensure:
        - Every damage/casualty item has a 'confidence' field.
        - Internal _source and _cost_totals_raw keys are removed.
        - No field is left as an empty list if there was ANY data found.
        """
        for d in extracted.get("damages", []):
            d.setdefault("confidence", "high")
            d.pop("_source", None)

        for c in extracted.get("casualties", []):
            c.setdefault("confidence", "high")
            c.pop("_source", None)

        # Clean internal accumulator
        extracted.pop("_cost_totals_raw", None)

        # Log fields that are still empty (informational only — never remove)
        for field, val in extracted.items():
            if isinstance(val, list) and not val:
                log.warning(
                    "  [partial-output] '%s' is empty — no data found across all passes.",
                    field,
                )

    # ═══════════════════════════════════════════════════════════════════
    # Extraction sub-routines
    # ═══════════════════════════════════════════════════════════════════

    def _run_committee(
        self, texts: list[str], extracted: dict, confidence: str = "high"
    ) -> None:
        if not texts:
            log.info("  [committee] no blocks")
            return
        chunks = self._chunk_text("\n\n".join(texts), max_chars=3000)
        items: list[dict] = []
        for i, chunk in enumerate(chunks, 1):
            log.info("  [committee] chunk %d/%d", i, len(chunks))
            items.extend(self._llm_extract(_COMMITTEE_PROMPT.format(text=chunk)))
        extracted["committee_details"] = items
        log.info("  [committee] → %d members", len(items))

    def _run_damages_casualties(
        self, texts: list[str], extracted: dict, confidence: str = "high"
    ) -> None:
        if not texts:
            log.info("  [damages+casualties] no blocks")
            return
        chunks = self._chunk_text("\n\n".join(texts), max_chars=3000)
        damages, casualties = [], []
        for i, chunk in enumerate(chunks, 1):
            log.info("  [damages+casualties] chunk %d/%d", i, len(chunks))
            parsed = self._llm_extract_dict(
                _DAMAGES_CASUALTIES_PROMPT.format(text=chunk)
            )
            for d in (parsed.get("damages") or []):
                item_name = d.get("item") or d.get("damage_item", "")
                if item_name:
                    damages.append({
                        "damage_item":    item_name,
                        "description":    d.get("description"),
                        "estimated_loss": d.get("estimated_cost") or d.get("estimated_loss"),
                        "confidence":     confidence,
                    })
            for c in (parsed.get("casualties") or []):
                if c.get("name") or c.get("designation"):
                    c["confidence"] = confidence
                    casualties.append(c)

        extracted["damages"].extend(damages)
        extracted["casualties"].extend(casualties)
        log.info("  [damages] → %d | [casualties] → %d", len(damages), len(casualties))

    def _run_findings(
        self, texts: list[str], extracted: dict, confidence: str = "high"
    ) -> None:
        if not texts:
            log.info("  [findings] no blocks")
            return
        chunks = self._chunk_text("\n\n".join(texts), max_chars=3000)
        findings: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            log.info("  [findings] chunk %d/%d", i, len(chunks))
            parsed = self._llm_extract_dict(_FINDINGS_PROMPT.format(text=chunk))
            for f in (parsed.get("findings") or []):
                text_val = f.get("text", "") if isinstance(f, dict) else str(f)
                if text_val:
                    findings.append(text_val)
        extracted["findings_and_conclusions"].extend(findings)
        log.info("  [findings] → %d items", len(findings))

    def _run_recommendations(self, texts: list[str], extracted: dict) -> None:
        if not texts:
            log.info("  [recommendations] no blocks")
            return
        chunks = self._chunk_text("\n\n".join(texts), max_chars=3000)
        recs: list[str] = []
        for i, chunk in enumerate(chunks, 1):
            log.info("  [recommendations] chunk %d/%d", i, len(chunks))
            recs.extend(self._llm_extract(_RECOMMENDATIONS_PROMPT.format(text=chunk)))
        extracted["recommendations"] = recs
        extracted["system_improvements"] = self._extract_system_improvements(recs)
        log.info("  [recommendations] → %d | [system_improvements] → %d",
                 len(recs), len(extracted["system_improvements"]))

    # ═══════════════════════════════════════════════════════════════════
    # LLM helpers
    # ═══════════════════════════════════════════════════════════════════

    def _llm_call_raw(self, prompt: str) -> str:
        """Low-level: call Ollama and return raw content string."""
        if self._client is None:
            return ""
        extra = {"think": False} if self._disable_think else {}
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self._client.chat(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": _SYS},
                        {"role": "user",   "content": prompt},
                    ],
                    format="json",
                    options={
                        "temperature": self.temperature,
                        "num_predict": self.max_tokens,
                        **extra,
                    },
                )
                content = self._get_content(resp)
                if content:
                    return content
            except Exception as e:
                log.warning("LLM call attempt %d failed: %s", attempt, e)
        return ""

    def _llm_extract(self, prompt: str) -> list:
        """Call the LLM and return a parsed list (or [] on failure)."""
        content = self._llm_call_raw(prompt)
        if not content:
            return []
        parsed = safe_json_parse(content)
        if isinstance(parsed, dict):
            for v in parsed.values():
                if isinstance(v, list):
                    return v
            return []
        if isinstance(parsed, list):
            return parsed
        return []

    def _llm_extract_dict(self, prompt: str) -> dict:
        """Call the LLM and return a parsed dict (or {} on failure)."""
        content = self._llm_call_raw(prompt)
        if not content:
            return {}
        parsed = safe_json_parse(content)
        if isinstance(parsed, dict):
            return parsed
        return {}

    # ═══════════════════════════════════════════════════════════════════
    # Static helpers
    # ═══════════════════════════════════════════════════════════════════

    @staticmethod
    def _blank_extracted() -> dict[str, Any]:
        return {
            "committee_details":        [],
            "damages":                  [],
            "recommendations":          [],
            "findings_and_conclusions": [],
            "casualties":               [],
            "system_improvements":      [],
            "_cost_totals_raw":         [],   # internal; removed before output
        }

    @staticmethod
    def _get_content(response) -> str:
        content = (response.message.content or "").strip()
        if content:
            return content
        thinking = getattr(response.message, "thinking", None) or ""
        if thinking.strip().startswith("{") or thinking.strip().startswith("["):
            return thinking.strip()
        return content

    @staticmethod
    def _chunk_text(text: str, max_chars: int = 3000) -> list[str]:
        """Split text into chunks at paragraph boundaries."""
        if len(text) <= max_chars:
            return [text]
        chunks, current = [], ""
        for para in text.split("\n\n"):
            if len(current) + len(para) > max_chars and current:
                chunks.append(current.strip())
                current = para
            else:
                current = current + "\n\n" + para if current else para
        if current:
            chunks.append(current.strip())
        return chunks

    @staticmethod
    def _extract_system_improvements(rec_texts: list[str]) -> list[str]:
        """
        Heuristic: pull recommendations that mention systemic language
        (policy / training / procedure / inspection / audit / protocol)
        as 'system_improvements'.
        """
        keywords = {
            "policy", "training", "procedure", "inspection",
            "audit", "system", "protocol", "guideline", "overhaul",
        }
        return [t.strip() for t in rec_texts if any(kw in t.lower() for kw in keywords)]

    @staticmethod
    def _log_summary(extracted: dict, cost_validation: dict) -> None:
        log.info("─" * 60)
        log.info("Extraction summary:")
        log.info("  committee_details        : %d", len(extracted["committee_details"]))
        log.info("  damages                  : %d", len(extracted["damages"]))
        log.info("  casualties               : %d", len(extracted["casualties"]))
        log.info("  findings_and_conclusions : %d", len(extracted["findings_and_conclusions"]))
        log.info("  recommendations          : %d", len(extracted["recommendations"]))
        log.info("  system_improvements      : %d", len(extracted["system_improvements"]))
        log.info("  cost_validation.status   : %s", cost_validation.get("status"))
        log.info("  cost_validation.note     : %s", cost_validation.get("note"))
        log.info("─" * 60)
