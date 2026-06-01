# nodes/extraction/prompt_builder.py

import html
import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# ── CONTEXT WINDOW PROTECTION ──────────────────────────────────────────────────
# ~3.2 million characters ≈ 800,000 tokens.
# Stays safely under Gemini 1.5 Flash's 1M token limit.
# Accounts for the static prompt scaffolding (system block, instructions block,
# anti-hallucination block, XML tags) which add ~500-1000 chars of overhead
# that must be reserved from the budget before chunks are added.
MAX_PROMPT_CHARS     = 3_200_000
STATIC_OVERHEAD_CHARS = 2_000   # Conservative reservation for non-chunk prompt parts


class PromptBuilder:
    """
    Node 4 Component: The Prompt Engineer.

    Assembles the final string sent to the Gemini API.

    Design principles:
        - XML tagging isolates data from instructions — prevents prompt injection
        - HTML escaping on ALL user-supplied content — prevents XML structure corruption
        - Data first, instructions last — optimised for long-context LLMs
        - Accurate character budget tracking — prevents silent truncation errors
        - Empty/whitespace chunks are skipped — no wasted tokens sent to Gemini
    """

    @staticmethod
    def build_mega_prompt(
        chunks: List[Dict[str, Any]],
        user_query: str,
        system_instructions: str = "",
    ) -> str:
        """
        Assembles a structured prompt containing all provided chunks.
        Used for both broad queries (all chunks) and targeted queries
        (pre-filtered chunks) — the caller decides what chunks to pass in.

        Args:
            chunks (List[Dict]):  List of chunk dicts from Node 3. Each must have
                                  'text', 'page_number', 'chunk_index' keys.
            user_query (str):     The user's extraction query from the UI.
            system_instructions (str): Optional system persona/role instructions.

        Returns:
            str: The fully assembled prompt string ready to send to Gemini.

        Raises:
            ValueError: If chunks list is empty or user_query is blank.
        """

        # ── INPUT VALIDATION ───────────────────────────────────────────────
        # Catch bad inputs immediately — don't waste time building a broken prompt

        if not chunks:
            raise ValueError(
                "Extraction Error: No chunks provided to PromptBuilder. "
                "Ensure Node 3 produced chunks before calling Node 4."
            )

        # Empty query means Gemini receives no task — catch this explicitly
        if not user_query or not user_query.strip():
            raise ValueError(
                "Extraction Error: user_query is empty. "
                "The user must provide a query before running the pipeline."
            )

        logger.debug(f"PromptBuilder: Assembling prompt for {len(chunks)} chunks...")

        # ── CALCULATE EFFECTIVE BUDGET ─────────────────────────────────────
        # Reserve space for static blocks (system, instructions, anti-hallucination,
        # XML tags) so the budget check accurately reflects available space for chunks.
        # FIX: Original code only tracked chunk chars — static overhead was invisible,
        # meaning the budget could be silently exceeded by ~500-2000 chars.
        effective_budget = MAX_PROMPT_CHARS - STATIC_OVERHEAD_CHARS

        # ── BUILD PROMPT PARTS ─────────────────────────────────────────────
        # Using a list and joining once at the end is more memory-efficient
        # than repeated string concatenation for large prompts.
        prompt_parts: List[str] = []

        # ── 1. SYSTEM PERSONA (optional) ───────────────────────────────────
        # Placed first to establish Gemini's role before it sees any data.
        # html.escape prevents a malicious system string from breaking XML structure.
        if system_instructions and system_instructions.strip():
            safe_system = html.escape(system_instructions)
            prompt_parts.append(f"<system>\n{safe_system}\n</system>\n")

        # ── 2. DOCUMENT DATA BLOCK (long-context optimisation) ────────────
        # Data before instructions is the recommended pattern for long-context
        # LLMs — it anchors the model's attention on the source material first.
        prompt_parts.append("<document>")

        # FIX: Track chars as a running integer against the effective budget,
        # not against prompt_parts[0] which only captured the system block length.
        # The original code's char counter started from prompt_parts[0] but never
        # accounted for <document>, </document>, instructions, or anti-hallucination
        # blocks — making the budget check systematically underestimate usage.
        chunks_added      = 0
        chunk_chars_used  = 0
        skipped_empty     = 0

        for chunk in chunks:
            page_num  = chunk.get("page_number",  0)
            chunk_id  = chunk.get("chunk_index",  0)
            raw_text  = chunk.get("text",         "")

            # ── SKIP EMPTY/WHITESPACE CHUNKS ──────────────────────────────
            # FIX: Original code added whitespace-only chunks to the prompt,
            # wasting tokens on content that gives Gemini nothing to work with.
            if not raw_text or not raw_text.strip():
                skipped_empty += 1
                logger.debug(f"Skipping empty/whitespace chunk {chunk_id} on page {page_num}.")
                continue

            # ── ESCAPE CHUNK TEXT ──────────────────────────────────────────
            # CRITICAL: html.escape prevents chunk text containing < > & characters
            # from corrupting the XML structure of the prompt.
            # Without this, a chunk containing "</document>" could break the parser.
            safe_text = html.escape(raw_text)

            chunk_block = (
                f'<chunk page="{page_num}" id="{chunk_id}">\n'
                f'{safe_text}\n'
                f'</chunk>\n'
            )

            # ── TOKEN BUDGET ENFORCEMENT ───────────────────────────────────
            # Check before appending — not after — to prevent overshooting the budget.
            if chunk_chars_used + len(chunk_block) > effective_budget:
                logger.warning(
                    f"Token budget reached at chunk {chunk_id} (page {page_num}). "
                    f"Truncating: passed {chunks_added}/{len(chunks)} chunks. "
                    f"Consider reducing chunk_size or increasing pre-filter aggressiveness."
                )
                break

            prompt_parts.append(chunk_block)
            chunk_chars_used += len(chunk_block)
            chunks_added     += 1

        prompt_parts.append("</document>\n")

        if skipped_empty > 0:
            logger.info(f"Skipped {skipped_empty} empty/whitespace chunks.")

        # ── GUARD: Nothing useful was added ───────────────────────────────
        # If every chunk was empty or budget was exceeded on the first chunk,
        # there's nothing for Gemini to work with — fail loudly.
        if chunks_added == 0:
            raise ValueError(
                "Extraction Error: No non-empty chunks were added to the prompt. "
                "The document may be entirely whitespace after sanitation, "
                "or the token budget was exceeded on the very first chunk."
            )

        # ── 3. INSTRUCTIONS BLOCK (placed last — anchors LLM attention) ───
        # Placing the task after the data is a proven long-context prompting
        # technique — the model has read everything before receiving its task.
        safe_query = html.escape(user_query.strip())
        prompt_parts.append(
            f"<instructions>\n"
            f"Task: {safe_query}\n"
            f"</instructions>\n"
        )

        # ── 4. ANTI-HALLUCINATION ENFORCEMENT ─────────────────────────────
        # Explicit grounding instruction placed at the very end so it is the
        # last thing the model reads before generating its response.
        prompt_parts.append(
    "CRITICAL RULES — you must follow these exactly:\n\n"

    "RULE 1 — GROUNDING & EXTERNAL KNOWLEDGE:\n"
    "Base your answer STRICTLY on the text inside the <document> tags.\n"
    "DO NOT infer or assume. HOWEVER, if the user explicitly asks for a general\n"
    "explanation or external info, you may use outside knowledge.\n\n"

    "RULE 2 — VERBATIM CITATIONS:\n"
    "For every finding sourced from the document, you MUST copy the exact sentence\n"
    "that proves your answer. Do not paraphrase. Exact words only.\n"
    "IF you used external knowledge to answer the query, put 'EXTERNAL KNOWLEDGE' in\n"
    "the verbatim_quote field, and set the page_number to 0.\n\n"

    "RULE 3 — PAGE CITATIONS:\n"
    "For every finding you MUST include the 'page' attribute number from the\n"
    "<chunk> tag where you found the information. If a finding spans multiple\n"
    "chunks, use the page number where the key information appears.\n\n"

    "RULE 4 — CONFIDENCE SCORING:\n"
    "Assign a confidence score between 0.0 and 1.0 based on how directly the\n"
    "document text answers the query:\n"
    "  1.0 = exact match, finding is stated explicitly and unambiguously\n"
    "  0.7 = strong match, clearly implied by the text\n"
    "  0.4 = weak match, loosely related but not a direct answer\n\n"

    "RULE 5 — EMPTY RESULTS:\n"
    "If the answer is NOT found anywhere in the document, return an empty\n"
    "findings array []. DO NOT invent findings. DO NOT use placeholder text.\n\n"

    "RULE 6 — OUTPUT FORMAT:\n"
    "Return ONLY the following JSON structure. No markdown. No code blocks.\n"
    "No backticks. No explanations before or after. Raw JSON only.\n\n"

    "EXACT OUTPUT STRUCTURE:\n"
    "{\n"
    '  "query": "<repeat the exact user query here>",\n'
    '  "findings": [\n'
    "    {\n"
    '      "finding": "<one concise sentence summarising what was found>",\n'
    '      "verbatim_quote": "<exact word-for-word copy from the document>",\n'
    '      "page_number": <integer page number from the chunk tag>,\n'
    '      "confidence": <float between 0.0 and 1.0>\n'
    "    }\n"
    "  ]\n"
    "}\n\n"

    "EXAMPLE OF A CORRECT RESPONSE:\n"
    "{\n"
    '  "query": "Find all revenue figures",\n'
    '  "findings": [\n'
    "    {\n"
    '      "finding": "FY2023 annual revenue was 4.2 billion dollars.",\n'
    '      "verbatim_quote": "Total annual revenue for FY2023 was $4.2 billion.",\n'
    '      "page_number": 7,\n'
    '      "confidence": 0.97\n'
    "    }\n"
    "  ]\n"
    "}\n\n"

    "EXAMPLE OF AN INCORRECT RESPONSE (never do this):\n"
    "{\n"
    '  "query": "Find all revenue figures",\n'
    '  "findings": [\n'
    "    {\n"
    '      "finding": "The company performed well financially.",\n'
    '      "verbatim_quote": "The company had strong results.",\n'
    '      "page_number": 0,\n'
    '      "confidence": 0.5\n'
    "    }\n"
    "  ]\n"
    "}\n"
    "WRONG because: 'performed well financially' is a paraphrase not a finding,\n"
    "'had strong results' is not a verbatim quote, page_number 0 does not exist.\n"
    "---"
)

        # ── ASSEMBLE FINAL PROMPT ──────────────────────────────────────────
        # Single join at the end — avoids repeated string concatenation overhead
        # which would be significant for a 3M+ character prompt.
        final_prompt = "\n".join(prompt_parts)

        # ── OBSERVABILITY ──────────────────────────────────────────────────
        char_count       = len(final_prompt)
        estimated_tokens = char_count // 4   # ~4 chars per token approximation

        logger.info(
            f"PromptBuilder complete — "
            f"{chunks_added}/{len(chunks)} chunks included | "
            f"{skipped_empty} empty skipped | "
            f"{char_count:,} chars | "
            f"~{estimated_tokens:,} estimated tokens."
        )

        return final_prompt