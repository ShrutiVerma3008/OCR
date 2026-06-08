"""
prompts.py — LLM Prompt Templates for Section Classification
==============================================================
All prompts used to interact with Ollama / Qwen for document
section classification.

Prompts are designed for:
- OCR-corrupted text tolerance
- Heading-free recommendation detection
- Hindi + English mixed content
- Strict JSON-only output
"""

# ── System Prompt ───────────────────────────────────────────────────────────

CLASSIFIER_SYSTEM_PROMPT = """\
You are an information extraction engine for Indian railway accident \
investigation reports. You classify text blocks into document sections.

Rules:
- Return ONLY valid JSON matching the requested schema.
- Do not explain or add commentary.
- Do not hallucinate — if unsure, classify as "irrelevant".
- Tolerate OCR errors, misspellings, and garbled characters.
- Ignore signatures, stamps, and image artifacts.
- Text may be in Hindi, English, or both.
"""

# ── Section Classification Prompt ───────────────────────────────────────────

SECTION_CLASSIFICATION_PROMPT = """\
Classify the following text block into one of these categories:

* recommendation — Actionable directives, corrective measures, safety \
improvements. May NOT have a heading. Detect by advisory tone, corrective \
language, or operational directives (e.g. "should be", "must be ensured", \
"it is recommended", "needs to be improved").

* findings — Observations, causes, deficiencies, analysis of the accident. \
Includes root cause analysis, contributing factors, and investigation observations.

* committee — Official inquiry committee composition, names of committee members, inquiry officers, conveners, or designations of the officers conducting the inquiry. Absolutely do NOT mark names or roles of inquiry committee members as irrelevant (e.g. any officer list following "Consist of the Inquiry Committee" or containing "Convener/Member").

* injuries — Casualty information: killed, grievous, simple injuries. May appear as K/G/S, killed/grievous/simple, fatal/injured, or OCR-corrupted variants.

* damages — Property damage, cost estimates, damage to rolling stock, track, infrastructure, or equipment.

* evidence — Physical evidence descriptions, site inspection notes, material testing results, forensic analysis.

* witness — Witness statements, depositions, testimony summaries.

* appendix — Appendix content, annexures, supplementary material, reference tables.

* table — Tabular data, schedules, structured data in rows/columns.

* irrelevant — Headers, footers, page numbers, general non-inquiry signatures, OCR garbage, cover pages, table of contents, unrelated text.

Return ONLY valid JSON. Do not explain.

Text Block:
\"\"\"
{text_block}
\"\"\"
"""


def format_classification_prompt(text_block: str) -> str:
    """Format the section classification prompt with the given text block."""
    return SECTION_CLASSIFICATION_PROMPT.format(text_block=text_block)
