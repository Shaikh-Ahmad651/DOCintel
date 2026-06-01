# contracts/pipeline_schemas.py

from typing import List, Optional, Dict
from typing_extensions import Annotated
from pydantic import BaseModel, Field, field_validator


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# WHY THIS FILE EXISTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Every node in the pipeline passes data to the next node via dictionaries or objects.
# Without a contract, any node can return anything — a typo in a key name
# causes a silent bug that only surfaces 3 nodes later.
#
# This file is the single source of truth for:
#   1. What a Finding looks like (one extracted result from the AI)
#   2. What the ExtractionResult looks like (full AI response)
#   3. What sub-components like FilterReport and ChunkingConfig look like
#   4. What the final PipelineOutput looks like (what Node 5 and the UI receive)
#
# Pydantic enforces these AT RUNTIME — not just as type hints.
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━


# ── REUSABLE ANNOTATED TYPES (Pydantic V2) ────────────────────────────────────
# Centralises common field validation rules so they are defined once
# and reused across all models — change the rule in one place, applies everywhere.

StrippedStr = Annotated[
    str,
    Field(min_length=1, strip_whitespace=True)
]

ConfidenceScore = Annotated[
    float,
    Field(ge=0.0, le=1.0)
]


# ── FILTER REPORT SCHEMA ──────────────────────────────────────────────────────
# Mirrors the exact structure that nodes/sanitation/filter.py produces.
# FIX: Original schema used List[int] and Dict[str,str] which did not match
# Node 2's actual output — would have caused a Pydantic validation error
# the moment the real pipeline ran.

class DroppedPage(BaseModel):
    """
    Represents a single page that was dropped by Node 2's PageFilter.
    Matches the dict structure in filter.py's dropped_pages_audit list.
    """
    page: str = Field(
        ...,
        description="Page key e.g. 'page_3' — matches Node 2's page_key format.",
    )
    reason: str = Field(
        ...,
        description="Why the page was dropped — 'blank' or 'requires_ocr'.",
    )


class FilterStats(BaseModel):
    """
    Numeric summary of Node 2's filtering pass.
    Matches the 'stats' dict inside Node 2's filter_report exactly.
    """
    original_page_count: int = Field(..., ge=0)
    kept_page_count:     int = Field(..., ge=0)
    dropped_blank:       int = Field(..., ge=0)
    dropped_scan:        int = Field(..., ge=0)
    total_dropped:       int = Field(..., ge=0)


class FilterReport(BaseModel):
    """
    Full audit trail from Node 2.
    Matches the exact dict returned by PageFilter.apply() and carried
    forward by SanitationOrchestrator.process().
    """
    stats:         FilterStats              = Field(..., description="Numeric filter summary.")
    dropped_pages: List[DroppedPage]        = Field(
        default_factory=list,
        description="List of pages that were dropped with reasons.",
    )


# ── CHUNKING CONFIG SCHEMA ─────────────────────────────────────────────────────
# Mirrors the exact structure that nodes/chunking/orchestrator.py produces
# in its chunking_config field — matches TextTokenizer.get_config() output.

class ChunkingConfig(BaseModel):
    """
    Configuration parameters used by Node 3 to segment the text.
    Matches the dict returned by TextTokenizer.get_config() plus total_chunks.
    """
    chunk_size:     int           = Field(..., ge=1)
    chunk_overlap:  int           = Field(..., ge=0)
    stride:         int           = Field(..., ge=1)
    min_chunk_size: int           = Field(..., ge=1)
    total_chunks:   int           = Field(..., ge=0)


# ── FINDING ───────────────────────────────────────────────────────────────────
# Represents a single piece of intelligence extracted from the document.
# This is the atomic unit that flows from Node 4 → Node 5 → UI.
# Node 5 formats THIS object into emails, reports, Slack messages etc.

class Finding(BaseModel):
    """
    A single extracted finding from the document.

    Every field is required. verbatim_quote can be 'EXTERNAL KNOWLEDGE'
    when Gemini answers from outside the document — page_number is 0 in that case.
    """

    finding: StrippedStr = Field(
        ...,
        description="One concise sentence summarising what was found.",
    )

    verbatim_quote: StrippedStr = Field(
        ...,
        description=(
            "Exact word-for-word copy from the document that proves the finding. "
            "Set to 'EXTERNAL KNOWLEDGE' if the answer came from outside the document."
        ),
    )

    page_number: int = Field(
        ...,
        ge=0,
        description=(
            "Page number where the finding was located. "
            "0 means the finding came from external knowledge, not the document."
        ),
    )

    confidence: ConfidenceScore = Field(
        ...,
        description=(
            "How directly the document answers the query. "
            "1.0 = exact match. 0.7 = strongly implied. 0.4 = loosely related."
        ),
    )

    @field_validator("confidence")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        """Round confidence to 4 decimal places for clean display."""
        return round(v, 4)


# ── EXTRACTION RESULT ─────────────────────────────────────────────────────────
# The complete response from Node 4's AI extraction.
# llm_engine.py validates Gemini's raw JSON response against this model.
# If Gemini returns a wrong type or missing field — Pydantic raises immediately.

class ExtractionResult(BaseModel):
    """
    The validated output from the Gemini API call.
    Parsed and validated by llm_engine.py before anything else touches it.
    """

    query: StrippedStr = Field(
        ...,
        description="The original user query echoed back by the model.",
    )

    findings: List[Finding] = Field(
        default_factory=list,
        description=(
            "List of extracted findings. Empty list means nothing was found "
            "in the document — not an error, a valid result."
        ),
    )


# ── PIPELINE OUTPUT ───────────────────────────────────────────────────────────
# The final object that flows from Node 4 → Node 5 → app.py.
# Carries everything the UI needs to display results and Node 5 needs to format.
#
# IMPORTANT: selected_format travels in this object from app.py all the way
# to Node 5. Node 5 reads selected_format to decide which formatter to invoke.

class PipelineOutput(BaseModel):
    """
    The complete pipeline result handed to Node 5 and the UI.
    """
    extraction: ExtractionResult = Field(
        ...,
        description="The validated AI extraction result containing all findings.",
    )

    selected_format: StrippedStr = Field(
        ...,
        description="The export format selected by the user in the UI.",
    )

    # FIXED: Added formally to the Pydantic schema
    formatted_output: str = Field(
        default="",
        description="The final formatted string to be displayed or downloaded."
    )

    total_pages: int = Field(default=0, ge=0, description="Total pages in the original document.")
    pages_kept:  int = Field(default=0, ge=0, description="Pages that survived Node 2 filtering.")
    total_chunks: int = Field(default=0, ge=0, description="Total chunks produced by Node 3.")

    processing_time_seconds: float = Field(
        default=0.0,
        ge=0.0,
        description="Wall-clock time for the full pipeline run in seconds.",
    )

    source_file:   str = Field(default="unknown", description="Original filename of the uploaded PDF.")
    author:        str = Field(default="Unknown",  description="Author extracted from PDF metadata.")
    creation_date: str = Field(default="Unknown",  description="Creation date from PDF metadata.")

    filter_report: Optional[FilterReport] = Field(
        default=None,
        description="Node 2 filter audit trail — what pages were dropped and why.",
    )

    chunking_config: Optional[ChunkingConfig] = Field(
        default=None,
        description="Node 3 chunking settings — chunk size, overlap, stride.",
    )