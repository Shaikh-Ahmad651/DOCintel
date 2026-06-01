# nodes/chunking/tokenizer.py

import logging
from typing import Dict

logger = logging.getLogger(__name__)

# ── CONSTANTS ──────────────────────────────────────────────────────────────────
# Default character limit per chunk — balances context richness vs LLM limits.
# Gemini 1.5 Flash supports large contexts but smaller chunks = better precision.
DEFAULT_CHUNK_SIZE    = 1000   # characters per chunk
DEFAULT_CHUNK_OVERLAP = 200    # characters of overlap between consecutive chunks

# Minimum viable chunk size — chunks smaller than this are dropped as noise.
# A 50-char chunk would never contain enough context for meaningful AI extraction.
MIN_CHUNK_SIZE = 50


class TextTokenizer:
    """
    Node 3 Component: The Text Measurer.

    Responsible for two things only:
        1. Measuring the total character length of the cleaned document
        2. Calculating how many chunks the document will produce and
           what the character boundaries of each chunk will be

    This class does NOT split text — that is the Slicer's job.
    The Tokenizer purely produces the mathematical blueprint (chunk boundaries)
    that the Slicer will execute.

    Why character-based instead of token-based?
        Token counts vary by model and require loading a tokenizer library.
        Character counts are model-agnostic, deterministic, and require
        zero dependencies. At ~4 chars per token, 1000 chars ≈ 250 tokens —
        well within Gemini's per-request comfort zone.
    """

    def __init__(
        self,
        chunk_size:    int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        """
        Args:
            chunk_size (int):    Target character length of each chunk. Default 1000.
            chunk_overlap (int): Characters of overlap between consecutive chunks.
                                 Prevents context being cut at chunk boundaries.
                                 Default 200. Must be less than chunk_size.

        Raises:
            ValueError: If chunk_overlap >= chunk_size (would create infinite loop).
        """
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be less than "
                f"chunk_size ({chunk_size}) or chunking will never advance."
            )

        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap

        # The stride is how far we advance the window after each chunk.
        # stride = chunk_size - overlap ensures consecutive chunks share
        # `overlap` characters of context at their boundaries.
        self._stride = chunk_size - chunk_overlap

        logger.debug(
            f"TextTokenizer initialised — "
            f"chunk_size={chunk_size}, overlap={chunk_overlap}, stride={self._stride}"
        )

    # ── PUBLIC API ─────────────────────────────────────────────────────────────

    def measure(self, pages: Dict[str, dict]) -> Dict[str, dict]:
        """
        Measures the cleaned text across all pages and calculates the
        chunk boundary blueprint for each page.

        Operates only on pages that have a non-empty 'cleaned_text' field —
        blank, scanned, or unprocessable pages are passed through unchanged.

        Args:
            pages (Dict[str, dict]): The 'pages' dict from Node 2's sanitised payload.
                Each page must have a 'cleaned_text' key (added by TextCleaner).

        Returns:
            Dict[str, dict]: Same pages dict with a new 'token_data' field added
                to each processable page containing:
                    - char_count (int):       Total characters in cleaned_text
                    - estimated_chunks (int): How many chunks this page will produce
                    - chunk_boundaries (list): List of (start, end) character index tuples
                    - is_processable (bool):  Whether this page has enough text to chunk
        """
        if not pages:
            logger.warning("TextTokenizer received an empty pages dictionary.")
            return pages

        total_chars  = 0
        total_chunks = 0
        measured_pages = {}

        for page_key, page_data in pages.items():
            cleaned_text = page_data.get("cleaned_text", "")

            # Pages with no cleaned_text (blank/scanned) get a minimal token_data
            # so downstream nodes can check is_processable without KeyErrors
            if not cleaned_text:
                measured_pages[page_key] = {
                    **page_data,
                    "token_data": {
                        "char_count":        0,
                        "estimated_chunks":  0,
                        "chunk_boundaries":  [],
                        "is_processable":    False,
                    },
                }
                continue

            # Calculate chunk boundaries for this page's cleaned text
            boundaries       = self._calculate_boundaries(cleaned_text)
            char_count       = len(cleaned_text)
            estimated_chunks = len(boundaries)

            total_chars  += char_count
            total_chunks += estimated_chunks

            logger.debug(
                f"{page_key}: {char_count} chars → "
                f"{estimated_chunks} chunk(s) planned."
            )

            measured_pages[page_key] = {
                **page_data,
                "token_data": {
                    "char_count":       char_count,
                    "estimated_chunks": estimated_chunks,
                    "chunk_boundaries": boundaries,
                    "is_processable":   True,
                },
            }

        logger.info(
            f"TextTokenizer complete — "
            f"{total_chars:,} total chars across {len(measured_pages)} pages, "
            f"{total_chunks} total chunks planned."
        )

        return measured_pages

    # ── PRIVATE HELPERS ────────────────────────────────────────────────────────

    def _calculate_boundaries(self, text: str) -> list[tuple[int, int]]:
        """
        Calculates the (start, end) character index pairs for every chunk.
        Includes 'Smart Break' logic to snap boundaries to the nearest space,
        preventing words from being sliced in half.
        """
        boundaries  = []
        text_length = len(text)
        start       = 0

        while start < text_length:
            # 1. Tentative hard boundary
            end = min(start + self.chunk_size, text_length)

            # 2. SMART BREAK: Snap to the nearest space to avoid cutting words.
            # Only applies when we are not already at the end of the document.
            if end < text_length:
                last_space = text.rfind(" ", start, end)
                # If a space was found within the last 50 chars of the chunk, cut there.
                # If no space found in that window, fall back to the hard cut.
                if last_space != -1 and (end - last_space) < 50:
                    end = last_space

            # 3. Validate chunk size — drop anything below the minimum threshold
            chunk_length = end - start
            if chunk_length >= MIN_CHUNK_SIZE:
                boundaries.append((start, end))
            else:
                logger.debug(
                    f"Dropped undersized boundary ({start}, {end}) — "
                    f"{chunk_length} chars is below MIN_CHUNK_SIZE ({MIN_CHUNK_SIZE})."
                )

            # 4. Stop if we have consumed the entire text
            if end >= text_length:
                break

            # 5. Advance the window for the next chunk.
            # Calculated from actual `end` (not theoretical) so overlap remains
            # mathematically perfect even when Smart Break shifts the cut point.
            start = end - self.chunk_overlap

        return boundaries

    def get_config(self) -> dict:
        """
        Returns the current tokenizer configuration.
        Used by the orchestrator to attach chunking settings to the payload
        for downstream visibility.
        """
        return {
            "chunk_size":     self.chunk_size,
            "chunk_overlap":  self.chunk_overlap,
            "stride":         self._stride,
            "min_chunk_size": MIN_CHUNK_SIZE,
        }