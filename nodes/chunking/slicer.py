# nodes/chunking/slicer.py

import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)


class TextSlicer:
    """
    Node 3 Component: The Text Cutter.

    Receives the measured pages dict from TextTokenizer (which contains
    the pre-calculated chunk_boundaries blueprint) and physically executes
    the cuts — producing a flat list of chunks across the entire document.

    Each chunk carries:
        - The actual text content
        - Its source page number (for citation accuracy in Node 4)
        - Its position within that page (chunk index)
        - Its absolute index across the whole document

    Why a flat list and not a per-page structure?
        Node 4 (AI Extraction) needs to search across the entire document,
        not page by page. A flat list lets the AI engine iterate all chunks
        in one loop regardless of which page they came from.
    """

    @staticmethod
    def slice(pages: Dict[str, dict]) -> List[Dict[str, Any]]:
        """
        Executes the chunk cuts defined by TextTokenizer's boundary blueprint.

        Args:
            pages (Dict[str, dict]): The measured pages dict from TextTokenizer.
                Each processable page must have:
                    - 'cleaned_text' (str): The text to slice
                    - 'token_data' (dict): Must contain 'chunk_boundaries' and
                      'is_processable' as set by TextTokenizer

        Returns:
            List[Dict[str, Any]]: Flat list of chunk dicts, each containing:
                - chunk_index (int):    Absolute position across entire document (0-based)
                - page_key (str):       Source page key e.g. "page_3"
                - page_number (int):    Human-readable page number extracted from page_key
                - chunk_on_page (int):  Position of this chunk within its source page (1-based)
                - text (str):           The actual chunk text content
                - char_count (int):     Character length of this chunk

        Raises:
            ValueError: If a page marked as processable is missing required fields.
        """
        if not pages:
            logger.warning("TextSlicer received an empty pages dictionary.")
            return []

        all_chunks: List[Dict[str, Any]] = []
        global_chunk_index = 0

        for page_key, page_data in pages.items():
            token_data = page_data.get("token_data", {})

            # Skip pages the Tokenizer marked as non-processable
            if not token_data.get("is_processable", False):
                logger.debug(f"Slicer skipping '{page_key}' — marked as non-processable.")
                continue

            cleaned_text = page_data.get("cleaned_text", "")
            boundaries   = token_data.get("chunk_boundaries", [])

            # Guard against processable pages with missing data
            if not cleaned_text or not boundaries:
                logger.warning(
                    f"'{page_key}' is marked processable but has no text or boundaries. "
                    f"Skipping."
                )
                continue

            # Extract the integer page number from the key e.g. "page_3" → 3
            # Used in the chunk payload so Node 4 can attach citations
            try:
                page_number = int(page_key.replace("page_", ""))
            except ValueError:
                # If the key format is unexpected, default to 0 rather than crashing
                page_number = 0
                logger.warning(
                    f"Could not parse page number from key '{page_key}'. "
                    f"Defaulting page_number to 0."
                )

            # ── EXECUTE THE CUTS ───────────────────────────────────────────
            # ── EXECUTE THE CUTS ───────────────────────────────────────────
            for chunk_on_page, (start, end) in enumerate(boundaries, start=1):
                # Cut the text and strip any leading/trailing spaces left by the Smart Break
                chunk_text = cleaned_text[start:end].strip()

                # Failsafe: Don't append empty chunks if they were just whitespace
                if not chunk_text:
                    continue

                all_chunks.append({
                    "chunk_index":   global_chunk_index,
                    "page_key":      page_key,
                    "page_number":   page_number,
                    "chunk_on_page": chunk_on_page,
                    "text":          chunk_text,
                    "char_count":    len(chunk_text), # Measure after stripping
                })

                global_chunk_index += 1

            logger.debug(
                f"Sliced '{page_key}' into {len(boundaries)} chunk(s)."
            )

        logger.info(
            f"TextSlicer complete — {len(all_chunks)} total chunks "
            f"produced across {len(pages)} pages."
        )

        return all_chunks