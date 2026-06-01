# nodes/formatting/formatter.py

import json
import logging
import os
import asyncio
from typing import Any, Dict

import google.generativeai as genai
from dotenv import load_dotenv

from contracts.pipeline_schemas import ExtractionResult

logger = logging.getLogger(__name__)

load_dotenv()

# ── FORMAT ROUTING ─────────────────────────────────────────────────────────────
TEMPLATE_FORMATS = {
    "Raw System Data (JSON)",
    "Bullet Points & Citations",
    "Formal Report",
}

GEMINI_FORMATS = {
    "Slack Message (Scannable)",
    "Professional Email",
    "Executive Summary",
    "Meeting Minutes",
    "WhatsApp Message",
    "Key-Value Pairs",
}

ALL_SUPPORTED_FORMATS = TEMPLATE_FORMATS | GEMINI_FORMATS


class OutputFormatter:
    """
    Node 6 Component: The Format Engine.

    Routes each format request to the correct handler:
        - Template formats: pure Python, instant, no API call
        - Gemini formats: asynchronous Gemini API call, natural language output
    """

    def __init__(self) -> None:
        # ── GEMINI CLIENT ──────────────────────────────────────────────────
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        model_name = os.getenv("GEMINI_MODEL", "gemini-1.5-flash").strip()

        # Check if key exists, but DO NOT call genai.configure() here.
        # llm_engine.py already configures the global SDK state. 
        # Re-configuring it here can cause thread-safety crashes.
        if api_key and api_key != "your_gemini_api_key_here":
            self._gemini_model = genai.GenerativeModel(model_name)
            logger.debug(f"OutputFormatter Gemini client initialised — model: {model_name}")
        else:
            self._gemini_model = None
            logger.warning(
                "OutputFormatter: No valid API key found. "
                "Gemini-based formats will not be available."
            )

    # ── PUBLIC API (ASYNC) ─────────────────────────────────────────────────────

    async def format_async(
        self,
        extraction: ExtractionResult,
        selected_format: str,
    ) -> str:
        """
        Asynchronously routes the extraction result to the correct formatter.
        """
        if selected_format not in ALL_SUPPORTED_FORMATS:
            raise ValueError(
                f"Formatting Error: '{selected_format}' is not a supported format. "
                f"Supported formats: {sorted(ALL_SUPPORTED_FORMATS)}"
            )

        logger.info(f"Formatting output as: '{selected_format}'")

        if selected_format in TEMPLATE_FORMATS:
            # Template rendering is fast enough to run synchronously
            return self._render_template(extraction, selected_format)
        else:
            # Gemini rendering must be awaited
            return await self._render_with_gemini_async(extraction, selected_format)

    # ── TEMPLATE FORMATTERS ────────────────────────────────────────────────────

    def _render_template(self, extraction: ExtractionResult, fmt: str) -> str:
        if fmt == "Raw System Data (JSON)":
            return self._format_json(extraction)
        elif fmt == "Bullet Points & Citations":
            return self._format_bullets(extraction)
        elif fmt == "Formal Report":
            return self._format_report(extraction)
        raise ValueError(f"No template handler for format: {fmt}")

    @staticmethod
    def _format_json(extraction: ExtractionResult) -> str:
        return json.dumps(extraction.model_dump(), indent=2, ensure_ascii=False)

    @staticmethod
    def _format_bullets(extraction: ExtractionResult) -> str:
        if not extraction.findings:
            return f"Query: {extraction.query}\n\nNo findings were extracted from the document."

        lines = [f"QUERY: {extraction.query}", ""]
        for i, f in enumerate(extraction.findings, 1):
            lines.append(f"• {f.finding}")
            lines.append(f'  Citation: "{f.verbatim_quote}"')
            lines.append(f"  Page: {f.page_number}  |  Confidence: {f.confidence:.0%}")
            lines.append("")
        return "\n".join(lines).strip()

    @staticmethod
    def _format_report(extraction: ExtractionResult) -> str:
        if not extraction.findings:
            return (
                f"INTELLIGENCE REPORT\n{'=' * 54}\n"
                f"Query: {extraction.query}\n\n"
                f"No findings were extracted from the document.\n"
                f"{'=' * 54}"
            )

        lines = [
            "INTELLIGENCE REPORT",
            "=" * 54,
            f"Query:    {extraction.query}",
            f"Findings: {len(extraction.findings)}",
            "=" * 54,
            "",
            "EXTRACTED FINDINGS",
            "-" * 54,
        ]
        for i, f in enumerate(extraction.findings, 1):
            lines += [
                f"\n{i}. {f.finding}",
                f"   Source:     Page {f.page_number}",
                f'   Quote:      "{f.verbatim_quote}"',
                f"   Confidence: {f.confidence:.0%}",
            ]
        lines += ["", "-" * 54, "END OF REPORT"]
        return "\n".join(lines)

    # ── GEMINI FORMATTERS (ASYNC) ──────────────────────────────────────────────

    async def _render_with_gemini_async(self, extraction: ExtractionResult, fmt: str) -> str:
        """
        Asynchronously sends the findings to Gemini with a format-specific instruction.
        """
        if self._gemini_model is None:
            raise RuntimeError(
                f"Formatting Error: Cannot render '{fmt}' — "
                f"Gemini API key is not configured in .env"
            )

        if not extraction.findings:
            findings_text = "No findings were extracted from the document."
        else:
            findings_parts = []
            for i, f in enumerate(extraction.findings, 1):
                findings_parts.append(
                    f"Finding {i}:\n"
                    f"  Summary: {f.finding}\n"
                    f"  Verbatim Quote: \"{f.verbatim_quote}\"\n"
                    f"  Page: {f.page_number}\n"
                    f"  Confidence: {f.confidence:.0%}"
                )
            findings_text = "\n\n".join(findings_parts)

        instruction = self._get_format_instruction(fmt, extraction.query)

        # ── ANTI-PREAMBLE SYSTEM DIRECTIVE ─────────────────────────────────
        prompt = (
            f"<system>\n"
            f"You are a strict text formatter. You output ONLY the final formatted "
            f"document. You are forbidden from using conversational filler like "
            f"'Here is your report' or 'Let me know if you need changes'.\n"
            f"</system>\n\n"
            f"QUERY: {extraction.query}\n\n"
            f"FINDINGS:\n{findings_text}\n\n"
            f"TASK:\n{instruction}"
        )

        try:
            logger.info(f"Dispatching async Gemini call for '{fmt}' formatting...")
            
            # Use the non-blocking async method
            response = await self._gemini_model.generate_content_async(prompt)
            result = response.text.strip()

            if not result:
                raise ValueError("Gemini returned an empty formatting response.")

            # Sanitize stray markdown blocks in case Gemini ignores instructions
            if result.startswith("```"):
                result = "\n".join(result.split("\n")[1:])
            if result.endswith("```"):
                result = "\n".join(result.split("\n")[:-1])

            logger.info(f"Gemini formatting complete for '{fmt}'.")
            return result.strip()

        except Exception as e:
            raise RuntimeError(
                f"Formatting Error: Gemini failed to format as '{fmt}': "
                f"{type(e).__name__}: {str(e)}"
            ) from e

    @staticmethod
    def _get_format_instruction(fmt: str, query: str) -> str:
        instructions = {
            "Professional Email": (
                "Write a professional business email presenting these findings. "
                "Include a clear subject line, professional greeting, structured body "
                "with the findings presented clearly, source citations in parentheses, "
                "and a professional sign-off. Tone: formal and concise."
            ),
            "Slack Message (Scannable)": (
                "Write a scannable Slack message presenting these findings. "
                "Use Slack markdown: *bold* for key points, bullet points for findings, "
                "and keep each point to one line. Include page citations inline. "
                "Tone: professional but conversational. Maximum 20 lines."
            ),
            "Executive Summary": (
                "Write a concise executive summary of these findings. "
                "Start with a one-sentence overview, then present each key finding "
                "as a short paragraph. Include page references. "
                "Tone: authoritative, concise, business-focused. Maximum 200 words."
            ),
            "Meeting Minutes": (
                "Format these findings as professional meeting minutes. "
                "Include: Topic/Agenda item, Key Points Discussed (one per finding "
                "with page reference), and Action Items section. "
                "Tone: formal, structured, third-person."
            ),
            "WhatsApp Message": (
                "Write a casual WhatsApp message summarising these findings. "
                "Plain text only — no markdown, no bullet symbols. "
                "Use numbered points. Keep it short and readable on mobile. "
                "Tone: friendly and informal. Maximum 10 lines."
            ),
            "Key-Value Pairs": (
                "Format these findings as clean key-value pairs. "
                "Each finding becomes: FINDING_N: <summary> | PAGE: <number> | "
                "CONFIDENCE: <percentage>. One finding per line. "
                "No additional text — just the key-value pairs."
            ),
        }

        return instructions.get(
            fmt,
            f"Format these findings appropriately for: {fmt}. "
            f"Be clear, concise, and include page citations."
        )