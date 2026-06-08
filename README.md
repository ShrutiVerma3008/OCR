<div align="center">

<!-- Animated Header Banner -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0F1B2D,50:1A3A5C,100:2E7D8A&height=200&section=header&text=Railway%20Doc%20Intelligence&fontSize=42&fontColor=E8F4F8&fontAlignY=38&desc=Offline%20%7C%20GPU-Accelerated%20%7C%20Multilingual%20Accident%20Report%20Parser&descAlignY=58&descSize=16&descColor=9ECFDF&animation=fadeIn"/>

<br/>

<!-- Badges Row 1 -->
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![PaddleOCR](https://img.shields.io/badge/PaddleOCR-v3.6-0068FF?style=for-the-badge&logo=paddlepadding&logoColor=white)](https://github.com/PaddlePaddle/PaddleOCR)
[![Ollama](https://img.shields.io/badge/Ollama-Qwen2.5-FF6B35?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.ai)

<!-- Badges Row 2 -->
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)](LICENSE)
[![Offline](https://img.shields.io/badge/Runs-100%%20Offline-6366F1?style=for-the-badge&logo=shield&logoColor=white)](#)
[![GPU](https://img.shields.io/badge/Multi--GPU-Supported-F59E0B?style=for-the-badge&logo=nvidia&logoColor=white)](#architecture)
[![Status](https://img.shields.io/badge/Status-Active%20Dev-EF4444?style=for-the-badge)](#)

<br/>

<p align="center">
  <a href="#-the-problem">Problem</a> •
  <a href="#-solution">Solution</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-tech-stack">Stack</a> •
  <a href="#-quickstart">Quickstart</a> •
  <a href="#-output-schema">Output</a> •
  <a href="#-extraction-strategy">Strategy</a> •
  <a href="#-troubleshooting">Debug</a>
</p>

</div>

---

## 🚨 The Problem

> **Indian Railway accident investigation reports are a nightmare to parse.**

Every report is a scanned PDF — photographed, converted to image, then wrapped in a PDF container. They arrive with:

| Challenge | Reality |
|---|---|
| 🔡 **OCR noise** | Garbled words, broken sentences, merged characters |
| 🌐 **Dual language** | Hindi + English mixed on the same page |
| 📐 **No standard format** | Each division uses a different template |
| 📊 **Broken tables** | Cost tables appear as plain text fragments after OCR |
| 📍 **Misaligned columns** | Multi-column layouts shatter into random word order |
| 🔒 **Air-gapped infra** | Cloud APIs are not an option — everything runs offline |

The goal: extract three critical data points from every report — **damages & costs**, **casualties**, and **findings** — reliably, regardless of which format the report uses.

---

## 💡 Solution

```
Scanned PDF  →  GPU OCR  →  Layout Parse  →  Smart Block Merge  →  LLM Extract  →  Structured JSON
```

A fully offline, GPU-accelerated document intelligence pipeline that combines:

- **Dual-GPU PaddleOCR** (Hindi on GPU 0, English on GPU 1)
- **DocLayout-YOLO** for spatial region detection
- **Column-aware block merging** to reassemble shattered multi-column text
- **5-pass agentic extraction** that mines *every* block, not just labelled ones
- **Local Ollama LLM** for structured, schema-validated extraction
- **Financial cross-validation** with rupee parser (handles ₹, lakhs, crores)

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A([📄 Scanned PDF]) --> B[🔍 PDF Ingestor\nPyMuPDF · 300 DPI burst]
    B --> C{Text Layer?}
    C -- Yes --> D[Skip OCR\nUse embedded text]
    C -- No --> E[🖼️ OpenCV Preprocess]

    E --> E1[Deskew\nProjection Profile]
    E --> E2[Denoise\nNon-local Means]
    E --> E3[CLAHE Enhance\nContrast Correction]

    E1 & E2 & E3 --> F[⚡ Dual-GPU PaddleOCR v3.6]
    F --> F1[GPU 0\nHindi OCR]
    F --> F2[GPU 1\nEnglish OCR]
    F1 & F2 --> G[📐 DocLayout-YOLO\n10-class layout model]

    G --> H[🧩 Block Builder\nColumn-aware proximity merge]
    H --> H1[Fragment Absorption\nmerge blocks < 3 words]

    H1 --> I[🏷️ Section Classifier\nOllama · Qwen2.5]
    I --> J[🔎 5-Pass Extractor]

    J --> J1[Pass 1: Labelled blocks\nHigh confidence]
    J --> J2[Pass 2: All blocks\nFinancial signal scan]
    J --> J3[Pass 3: Deduplicate\nNormalise + merge]
    J --> J4[Pass 4: Cost validator\n₹ parser + total check]
    J --> J5[Pass 5: Confidence flags\nStamp + warn]

    J1 & J2 & J3 & J4 & J5 --> K[(📦 extracted.json)]
    K --> L[📝 Markdown Report]

    style A fill:#1e3a5f,color:#9ecfdf,stroke:#2e7d8a
    style K fill:#1a3a1a,color:#86efac,stroke:#22c55e
    style L fill:#1a3a1a,color:#86efac,stroke:#22c55e
    style F fill:#3d1a00,color:#fdba74,stroke:#f59e0b
    style F1 fill:#2d1a00,color:#fcd34d,stroke:#f59e0b
    style F2 fill:#2d1a00,color:#fcd34d,stroke:#f59e0b
```

---

## 🧰 Tech Stack

<table>
<tr>
<td width="50%">

### 🔬 Core Processing
| Module | Library | Purpose |
|---|---|---|
| PDF Ingestion | `PyMuPDF` + `pikepdf` | Burst to 300DPI PNG, detect text layers |
| Deskewing | `OpenCV` + NumPy | Projection-profile rotation correction |
| Denoising | `OpenCV` fastNlMeans | Non-local means noise removal |
| Contrast | `OpenCV` CLAHE | Adaptive histogram equalisation |

</td>
<td width="50%">

### 🤖 AI / ML
| Module | Library | Purpose |
|---|---|---|
| OCR Engine | `PaddleOCR v3.6` | Dual-pass Hindi + English recognition |
| Layout | `DocLayout-YOLO` | 10-class document region detection |
| Classification | `Ollama` + `Qwen2.5vl` | Section labelling |
| Extraction | `Ollama` + `Qwen2.5vl` | Schema-validated JSON extraction |

</td>
</tr>
<tr>
<td>

### 📐 Infrastructure
| Module | Library | Purpose |
|---|---|---|
| Schemas | `Pydantic v2` | Output validation |
| Config | `PyYAML` | Pipeline configuration |
| GPU Control | `CUDA 12.1` | RTX 4500 Ada acceleration |

</td>
<td>

### 📂 Project Layout
```
railway_doc_ai/
├── ingestor.py          # PDF → PNG burst
├── preprocessing/       # deskew · denoise · enhance
├── ocr/                 # paddle_engine.py
├── layout/              # layout_parser.py · block_builder.py
├── classification/      # classifier.py · prompts.py
├── extraction/          # extractor.py · prompts.py
├── database/            # schema · storage
└── validation/          # validate_env.py
```

</td>
</tr>
</table>

---

## ⚡ Quickstart

### 1. Environment Setup

```bash
# Create the conda environment (offline-capable)
bash setup_env.sh

# Activate
conda activate ocr_pipeline

# Verify GPU stack
python validate_env.py
```

### 2. Start Ollama

```bash
# Pull the extraction model (do once, works offline after)
ollama pull qwen2.5vl:latest

# Start the server
ollama serve
```

### 3. Run the Full Pipeline

```bash
cd /home/shruti/Documents/railway_doc_ai

# Single PDF — full pipeline (OCR + classify + extract)
python run_pipeline.py --pdf input_pdfs/SWR_MYS_31.12.2020.pdf

# Output appears at:
#   output/SWR_MYS_31.12.2020/
#   ├── ocr_raw.json       ← raw PaddleOCR bounding boxes
#   ├── layout_raw.json    ← DocLayout-YOLO regions
#   ├── result.json        ← merged semantic blocks
#   └── extracted.json     ← final structured data ✅
```

### 4. Re-run Extraction Only (Fast — skips OCR)

```bash
# Tune prompts → reclassify → re-extract without re-running OCR
python run_reclassify.py --pdf input_pdfs/SWR_MYS_31.12.2020.pdf

# Or directly on existing result.json
python run_extraction.py --result output/SWR_MYS_31.12.2020/result.json

# With verbose output + strategy log
python run_extraction.py --result output/SWR_MYS_31.12.2020/result.json --verbose
```

### 5. View Extraction Strategy

```bash
python run_extraction.py --strategy
```

---

## 📦 Output Schema

`extracted.json` contains:

```jsonc
{
  "committee_details": [
    { "name": "Shri A.K. Sharma", "designation": "Dy. CE/Con", "role": "Convener", "department": "Civil" }
  ],

  "damages": [
    {
      "item": "Damage to Rolling Stock",
      "description": "Locomotive WDP4 No. 20048 derailed — cab damaged",
      "estimated_cost": "Rs. 4,52,000",
      "source_type": "table",
      "confidence": "high"
    },
    {
      "item": "Damage to Permanent Way",
      "description": "Track displaced over 320m, 4 fish plates broken",
      "estimated_cost": "Rs. 12,00,000",
      "source_type": "paragraph",
      "confidence": "high"
    }
  ],

  "cost_of_damages": {
    "line_items": [
      { "item": "Damage to Rolling Stock", "cost": "Rs. 4,52,000", "note": "table" },
      { "item": "Damage to Permanent Way", "cost": "Rs. 12,00,000", "note": "paragraph" }
    ],
    "total_estimated_loss": "Rs. 16.52 lakhs",
    "total_source": "derived_from_damages_array",
    "currency_unit": "rupees",
    "cross_validation": {
      "status": "computed_from_damage_items",
      "note": "Costs derived from damages[] — no separate cost section found"
    }
  },

  "casualties": [
    { "name": "Shri Ramesh Patel", "designation": "Loco Pilot", "nature": "grievous injury", "department": "Traction", "confidence": "high" }
  ],

  "findings_and_conclusions": [
    { "finding_number": 1, "text": "The accident was caused by fractured fish plate at km 234/6-7 on the Up Main line.", "category": "proximate_cause" },
    { "finding_number": 2, "text": "GR & SR Rule 4.01 was violated — track inspection log was not maintained.", "category": "rule_violation" }
  ],

  "recommendations": [ "Mandatory ultrasonic testing of fish plates every 3 months on this section." ],

  "system_improvements": [ "Install TPWS (Train Protection and Warning System) on the section." ]
}
```

---

## 🔎 5-Pass Extraction Strategy

The extractor **does not trust classifier labels alone**. It runs five passes to ensure nothing is missed:

```
┌─────────────────────────────────────────────────────────────────┐
│  PASS 1 │ Primary blocks only (classifier-labelled)             │
│         │ confidence = "high"                                    │
├─────────────────────────────────────────────────────────────────┤
│  PASS 2 │ ALL blocks (table / paragraph / unknown / appendix)   │
│         │ Scan for ₹ signals, casualty names, finding language  │
│         │ confidence = "low"                                     │
├─────────────────────────────────────────────────────────────────┤
│  PASS 3 │ Deduplicate by normalised item name + (name, desig)   │
│         │ High-confidence version always wins                    │
├─────────────────────────────────────────────────────────────────┤
│  PASS 4 │ Cost table auto-detection (≥2 rupee lines/block)      │
│         │ TABLE_RECONSTRUCTION_PROMPT → COST_OF_DAMAGES_PROMPT  │
│         │ INR parser handles: Rs., ₹, lakhs, crores, /-         │
│         │ Line-item sum vs. reported total cross-validation      │
├─────────────────────────────────────────────────────────────────┤
│  PASS 5 │ Confidence stamps + empty-field warnings              │
│         │ Never removes items — partial data > no data          │
└─────────────────────────────────────────────────────────────────┘
```

**Why this matters:** Railway reports don't have a standard structure. Costs appear as:
- A formal table in a "Statement of Losses" section
- Sub-items inside a "Damages" paragraph
- A single summary line: *"Total loss estimated at Rs. 45 lakhs"*
- Scattered across multiple pages

The 5-pass strategy handles all of these without any manual configuration per report.

---

## 🐛 Troubleshooting

<details>
<summary><b>OCR silently falling back to CPU</b></summary>

**Symptom:** Pipeline runs slowly, GPU utilisation is 0%.

**Fix:** PaddleOCR v3.6+ changed the device API. Ensure `paddle_engine.py` uses:
```python
# ✅ Correct
ocr = PaddleOCR(use_gpu=True, device="gpu:0", ...)

# ❌ Wrong (old API — silently falls back to CPU)
ocr = PaddleOCR(use_gpu=True, gpu_id=0, ...)
```
</details>

<details>
<summary><b>Qwen3 returns empty content (think mode)</b></summary>

**Symptom:** LLM responses are empty or contain only `<think>` tags.

**Fix:** In `config.yaml`, ensure:
```yaml
llm:
  model: qwen2.5vl:latest   # NOT qwen3 — qwen3 uses think mode by default
  options:
    think: false
```
Or pass `options={"think": False}` explicitly in your Ollama client call.
</details>

<details>
<summary><b>cost_of_damages is empty</b></summary>

**Symptom:** Damages are extracted correctly but `cost_of_damages` stays `{}`.

**Cause:** Your report has costs embedded inside the damages list, not in a separate cost section.

**Fix:** Ensure `_derive_costs_from_damages()` is called at the end of `extract_from_result()`:
```python
extracted = self._derive_costs_from_damages(extracted)
extracted = self._cross_validate_costs(extracted)
extracted = self._apply_confidence_flags(extracted)
return extracted
```
</details>

<details>
<summary><b>Blocks are tiny single-word fragments</b></summary>

**Symptom:** `result.json` contains hundreds of blocks with 1–2 words each.

**Cause:** Multi-column scans break into single words when merged without column awareness.

**Fix:** Verify `block_builder.py` uses column-lane binning before vertical proximity merge, and that the Fragment Absorption pass runs (merges blocks < 3 words into nearest neighbour).
</details>

---

## ⚙️ Configuration

`config.yaml` controls all pipeline parameters:

```yaml
ocr:
  languages: [hi, en]
  gpu_0: hindi          # GPU 0 → Hindi OCR
  gpu_1: english        # GPU 1 → English OCR + YOLO layout

layout:
  model: doclayout_yolo
  weights: weights/doclayout_yolo_docstructbench.pt
  conf_threshold: 0.35

classification:
  model: qwen2.5vl:latest
  options:
    think: false
    temperature: 0.1

extraction:
  model: qwen2.5vl:latest
  cost_block_threshold: 2    # min rupee-lines to flag a block as cost table
  chunk_size_chars: 4000
  options:
    think: false
    temperature: 0.0          # deterministic for structured output
```

---

## 📋 Supported Report Sections

The pipeline currently extracts these sections from Indian Railway accident investigation reports:

| Section | Alternate Headings Recognised |
|---|---|
| **Committee Details** | Composition of Committee, Members, Convener |
| **Damages** | Loss Assessment, Statement of Losses, Financial Impact, Estimated Loss |
| **Casualties** | Persons Injured, List of Injured, Staff Killed, Passengers Affected |
| **Findings** | Findings and Conclusions, Cause of Accident, Analysis, Observations |
| **Recommendations** | Recommendations of Committee, Advisory Directives |
| **System Improvements** | Systemic Issues, Preventive Measures, Corrective Actions |
| **Cost of Damages** | Derived from damages list OR separate cost table if present |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/improve-table-parser`
3. Test on at least 3 different report formats before submitting
4. Run `python validate_env.py` to confirm GPU stack is intact
5. Submit a Pull Request with sample `extracted.json` output

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:2E7D8A,50:1A3A5C,100:0F1B2D&height=120&section=footer&animation=fadeIn"/>

**Built for the Indian Railways · Runs completely offline · No data leaves your machine**

*If this helped you, consider starring ⭐ the repository*

</div>
