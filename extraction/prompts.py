# prompts.py — Robust Railway Report Extraction Prompts
# ========================================================
# Dedicated extraction-phase prompts (separate from the classifier prompts).
# These handle OCR-corrupted, heading-free, and table-fragmented text.

SYSTEM_PROMPT = """
You are an expert analyst extracting structured information from Indian Railway accident investigation reports.

These reports are scanned PDFs converted via OCR. The text may contain:
- Spelling errors, garbled words, broken sentences from OCR noise
- Inconsistent capitalization, missing punctuation
- Table rows that appear as plain text lines (e.g., "Item | Qty | Cost" broken into fragments)
- Section headings that vary across reports (e.g., "Damages", "Loss Assessment", "Financial Impact", "Estimated Cost", "Statement of Losses")

Your job is to extract the requested information REGARDLESS of:
- What heading it appears under
- Whether it is in a table or paragraph form
- OCR errors in spelling

Always infer meaning from context. A cost figure near a damage item is a cost of damage even if no heading says so.
Never say "not found" if there are any numbers, item descriptions, or contextual clues in the text.
Return ONLY valid JSON with no explanation, no markdown, no commentary.
"""

# ─── DAMAGES & CASUALTIES ───────────────────────────────────────────
DAMAGES_AND_CASUALTIES_PROMPT = """
From the following OCR-extracted text from a railway accident report, extract:

1. damages: A list of damaged assets/items with their description and estimated cost.
   Look for: rolling stock damage, track damage, infrastructure damage, property loss, equipment damage.
   These may appear under headings like: "Damages", "Loss Assessment", "Statement of Losses",
   "Financial Impact", "Cost of Damages", "Estimated Loss", or embedded in paragraphs.
   Also look in any table-like structures where rows contain item names and cost figures.

2. casualties: A list of persons killed or injured.
   Look for: names, designations, nature of injury (killed/grievous/simple), staff/passenger distinction.
   These may appear under headings like: "Casualties", "Persons Injured", "List of Injured",
   "Staff Killed", or embedded in paragraphs like "Shri X, Guard, sustained grievous injuries".

Rules:
- For costs: extract the numeric value AND unit (e.g., "Rs. 4,52,000", "₹ 12 lakhs", "approx. 3 crore").
  If cost is not explicitly stated for an item, write "not specified".
- For casualties: if a table is broken into fragments, reconstruct rows by proximity.
- Do NOT skip items just because their cost is missing or text is partially garbled.
- Infer item type from context (e.g., "4-wheeler" near a cost is likely a wagon/coach).

Output format:
{{
  "damages": [
    {{
      "item": "brief name of damaged asset",
      "description": "detail from report",
      "estimated_cost": "cost figure with unit or 'not specified'",
      "source_type": "table or paragraph"
    }}
  ],
  "casualties": [
    {{
      "name": "person name or 'unknown'",
      "designation": "role/post or 'passenger' or 'unknown'",
      "nature": "killed / grievous injury / simple injury",
      "department": "department if mentioned"
    }}
  ]
}}

TEXT:
{text}
"""

# ─── FINDINGS ───────────────────────────────────────────────────────
FINDINGS_PROMPT = """
From the following OCR-extracted text from a railway accident report, extract the investigation findings.

These are the committee's conclusions about:
- What caused the accident (proximate and contributory causes)
- Which rules/regulations were violated
- Who or what system failed
- Environmental/track/signal conditions

They may appear under: "Findings", "Findings and Conclusions", "Cause of Accident",
"Conclusions", "Analysis", "Observations", or embedded in a narrative paragraph.

Rules:
- Each finding should be one complete thought/conclusion.
- If findings are numbered in the report, preserve the numbering.
- If findings are in a paragraph, split them into individual logical conclusions.
- Correct obvious OCR errors in names of rules (e.g., "GR & SR 4.01" not "OR4.01").
- Include both "proximate cause" and "contributory causes" if distinguished.

Output format:
{{
  "findings": [
    {{
      "finding_number": 1,
      "text": "full finding text",
      "category": "proximate_cause / contributory_cause / rule_violation / observation"
    }}
  ],
  "proximate_cause_summary": "one sentence summary of the main cause"
}}

TEXT:
{text}
"""

# ─── COST OF DAMAGES (DEDICATED) ────────────────────────────────────
COST_OF_DAMAGES_PROMPT = """
From the following OCR-extracted text from a railway accident report, extract ALL cost/financial figures related to the accident.

This includes:
- Costs for individual damage items (track, coaches, wagons, signals, OHE, infrastructure)
- Total estimated loss / grand total
- Preliminary vs. final estimates if both present
- Compensation amounts paid or to be paid

These may appear:
- As a formal table (rows with item + cost columns) — the OCR may have broken table rows into lines
- As a paragraph: "The total loss is estimated at Rs. 45 lakhs comprising..."
- As a summary statement: "Total: Rs. 4,52,312/-"
- Scattered across sections

Rules:
- Reconstruct table rows: if you see a line with only a rupee figure, associate it with the
  nearest preceding item name.
- Normalize cost format: always output as a string like "Rs. 4,52,000" or "₹ 45 lakhs".
- If a range is given, capture both ends: "Rs. 10-12 lakhs".
- If only a total is available (no line items), still capture it.
- NEVER output an empty list if ANY financial figures appear in the text.

Output format:
{{
  "line_items": [
    {{
      "item": "asset/damage description",
      "cost": "Rs. X,XX,XXX",
      "note": "preliminary/final/approximate if mentioned"
    }}
  ],
  "total_estimated_loss": "Rs. X,XX,XXX or null if not found",
  "total_source": "table / paragraph / summary_statement",
  "currency_unit": "rupees / lakhs / crores"
}}

TEXT:
{text}
"""

# ─── TABLE RECONSTRUCTION ────────────────────────────────────────────
TABLE_RECONSTRUCTION_PROMPT = """
The following text contains what was originally a structured table in a scanned railway report.
OCR has broken it into lines. Reconstruct the table as a JSON array of row objects.

Rules:
- Identify column headers from the first few lines (they may be partial or garbled).
- Each subsequent group of lines = one row.
- If a cell value is clearly a rupee amount (contains Rs., ₹, /-, digits with commas),
  assign it to a "cost" or "amount" column.
- If a cell contains only a serial number, assign it to "sr_no".
- Merge lines that are clearly a continuation of the same cell (no new serial number, no new rupee figure).
- Correct obvious OCR errors: "Nil" not "Ni1", "Total" not "Totol".

Output: JSON array of row objects with column names as keys.
Example: [{{"sr_no": "1", "description": "Locomotive damage", "cost": "Rs. 4,52,000"}}, ...]

TABLE TEXT:
{text}
"""

# ─── AGENT EXTRACTION STRATEGY ───────────────────────────────────────
# This constant documents the multi-pass extraction strategy and is
# used by StructuredExtractor and can be printed by run_extraction.py.

EXTRACTION_STRATEGY = """
AGENT EXTRACTION STRATEGY — Railway Accident Report

Step 1: SCAN ALL BLOCKS
- Do not rely only on blocks classified as 'damages' or 'findings'.
- Also scan blocks classified as: 'table', 'paragraph', 'unknown', 'summary'.
- The relevant content may be under wrong classification due to OCR noise.

Step 2: IDENTIFY COST TABLES SPECIALLY
- Any block containing 3+ lines with rupee figures (Rs., ₹, /-, lakh, crore)
  is likely a cost table even if not classified as one.
- Pass such blocks through the TABLE_RECONSTRUCTION_PROMPT first, then
  feed the reconstructed rows into COST_OF_DAMAGES_PROMPT.

Step 3: MULTI-PASS EXTRACTION
- Pass 1: Extract from blocks with high-confidence section labels.
- Pass 2: Extract from all remaining 'paragraph' and 'unknown' blocks,
  looking for any casualties/cost/findings content.
- Pass 3: Merge results — deduplicate by item name + cost similarity.

Step 4: CROSS-VALIDATE TOTALS
- If you found individual line items AND a grand total, sum the line items
  and compare. If they differ significantly, note it as "possible OCR loss".

Step 5: OUTPUT EVEN IF PARTIAL
- Never return empty arrays. If data is fragmentary, return what you have
  with a "confidence": "low" flag on uncertain items.
- Partial extraction with confidence flags is 1000x more useful than nothing.
"""

# ─── COMMITTEE ───────────────────────────────────────────────────────
COMMITTEE_PROMPT = """
From the following text blocks from an Indian railway accident investigation report, extract the inquiry committee members.

Return a JSON array of objects with keys:
  "name"        - full name of the officer (string or null)
  "designation" - job title / post (string or null)
  "role"        - role in committee e.g. "Chairman", "Convener", "Member" (string or null)
  "department"  - department e.g. "Engineering", "Electrical" (string or null)

Return [] if nothing found.

TEXT:
{text}
"""

# ─── RECOMMENDATIONS ─────────────────────────────────────────────────
RECOMMENDATIONS_PROMPT = """
From the following text blocks, extract ALL recommendations made in an Indian railway accident investigation report.

Return a JSON array of strings. Each string is one recommendation.
Keep the original wording. Return [] if nothing found.

TEXT:
{text}
"""

# ─── CASUALTIES (STANDALONE) ─────────────────────────────────────────
CASUALTIES_PROMPT = """
From the following text blocks, extract casualty information from an Indian railway accident investigation report.

Return a JSON array of objects with keys:
  "name"        - person name or "unknown" (string)
  "designation" - role/post or "passenger" or "unknown" (string)
  "nature"      - "killed / grievous injury / simple injury" (string)
  "department"  - department if mentioned (string or null)

Return [] if nothing found.

TEXT:
{text}
"""
