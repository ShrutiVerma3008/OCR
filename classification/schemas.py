"""
schemas.py — Pydantic Models for Classification Output
========================================================
Defines strict schemas for LLM-structured output so that Ollama
can constrain its generation to valid JSON matching these shapes.
"""

from typing import Literal

from pydantic import BaseModel, Field


# ── Section Classification ──────────────────────────────────────────────────

SECTION_CATEGORIES = (
    "recommendation",
    "findings",
    "committee",
    "injuries",
    "damages",
    "evidence",
    "witness",
    "appendix",
    "table",
    "irrelevant",
)

SectionCategory = Literal[
    "recommendation",
    "findings",
    "committee",
    "injuries",
    "damages",
    "evidence",
    "witness",
    "appendix",
    "table",
    "irrelevant",
]


class ClassificationResult(BaseModel):
    """LLM output schema for section classification."""

    category: SectionCategory = Field(
        description="The classified category of the text block."
    )
    confidence: float = Field(
        ge=0.0, le=1.0,
        description="Classification confidence (0.0–1.0)."
    )
    reason: str = Field(
        description="Brief justification for the classification."
    )


class ClassifiedBlock(BaseModel):
    """A text block with its classification result."""

    page: int = Field(description="1-based page number.")
    block_id: str = Field(description="Block identifier, e.g. p1_b3.")
    classification: ClassificationResult
    text: str = Field(description="The original text of the block.")
