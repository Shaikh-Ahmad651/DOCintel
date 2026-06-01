# nodes/chunking/orchestrator.py

import logging
from typing import Any, Dict

from nodes.chunking.tokenizer import TextTokenizer
from nodes.chunking.slicer import TextSlicer

logger = logging.getLogger(__name__)


class ChunkingOrchestrator:
    """
    The Manager for Node 3 — Chunking.

    Receives the sanitised payload from Node 2 (SanitationOrchestrator)
    and returns a chunked payload ready for Node 4 (Extraction).

    Execution order is strict:
        Step 1 — Tokenizer (TextTokenizer)
            Measures cleaned text and calculates chunk boundary blueprints.
            Adds 'token_data' to each page.

        Step 2 — Slicer (TextSlicer)
            Executes the boundary cuts and produces a flat list of chunks
            across the entire document, each tagged with its source page number.

    What comes IN (from Node 2 SanitationOrchestrator):
        {
            "metadata":      { source_file, total_pages, author, ... },
            "filter_report": { stats, dropped_pages },
            "pages": {
                "page_1": {
                    "text":         "...",   # raw, preserved
                    "cleaned_text": "...",   # what we chunk
                    "is_empty":     False,
                    "requires_ocr": False
                },
                ...
            }
        }

    What goes OUT (to Node 4 ExtractionOrchestrator via pipeline_manager.py):
        {
            "metadata":       { ...same as Node 2... },
            "filter_report":  { ...same as Node 2... },
            "chunking_config": {
                "chunk_size":     1000,
                "chunk_overlap":  200,
                "stride":         800,
                "min_chunk_size": 50,
                "total_chunks":   47
            },
            "chunks": [
                {
                    "chunk_index":   0,
                    "page_key":      "page_1",
                    "page_number":   1,
                    "chunk_on_page": 1,
                    "text":          "...",
                    "char_count":    847
                },
                ...
            ]
        }
    """

    def __init__(
        self,
        chunk_size:    int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        """
        Args:
            chunk_size (int):    Target character length per chunk. Default 1000.
            chunk_overlap (int): Overlap between consecutive chunks. Default 200.
        """
        self._tokenizer = TextTokenizer(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

    def process(self, sanitation_payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes the full Node 3 chunking workflow.

        Args:
            sanitation_payload (Dict[str, Any]): The exact payload returned
                by Node 2's SanitationOrchestrator.process().

        Returns:
            Dict[str, Any]: Chunked payload with flat chunks list attached,
                ready to be handed to Node 4.

        Raises:
            ValueError: If the payload has no pages or all pages are empty.
            RuntimeError: If chunking fails unexpectedly, with traceback preserved.
        """
        source_file = sanitation_payload.get("metadata", {}).get("source_file", "unknown")
        logger.info(f"Node 3 Chunking Orchestrator triggered for: '{source_file}'")

        # ── GUARD: Validate incoming payload ──────────────────────────────
        if "pages" not in sanitation_payload:
            raise ValueError(
                "Chunking Error: Incoming payload is missing the 'pages' key. "
                "Ensure Node 2 completed successfully before calling Node 3."
            )

        pages = sanitation_payload["pages"]

        if not pages:
            raise ValueError(
                f"Chunking Error: No pages found in payload for '{source_file}'. "
                f"Node 2 may have dropped all pages."
            )

        try:
            # ── STEP 1: TOKENIZE ───────────────────────────────────────────
            # Measure cleaned text and calculate chunk boundary blueprints.
            # Adds 'token_data' to each page — does not cut any text yet.
            logger.info("Step 1 of 2: Running TextTokenizer...")
            measured_pages = self._tokenizer.measure(pages)

            # ── STEP 2: SLICE ──────────────────────────────────────────────
            # Execute the boundary cuts and produce the flat chunks list.
            # Each chunk is tagged with its source page number for citations.
            logger.info("Step 2 of 2: Running TextSlicer...")
            chunks = TextSlicer.slice(measured_pages)

            if not chunks:
                raise ValueError(
                    f"Chunking Error: No chunks were produced for '{source_file}'. "
                    f"The document may have no processable text after sanitation."
                )

            logger.info(
                f"Node 3 Chunking complete — "
                f"{len(chunks)} chunks ready for AI extraction."
            )

            # ── ASSEMBLE FINAL PAYLOAD ─────────────────────────────────────
            # Carry metadata and filter_report forward unchanged.
            # Attach chunking_config so Node 4 and the UI have full visibility.
            # Replace pages with the flat chunks list — pages are no longer needed.
            chunking_config = {
                **self._tokenizer.get_config(),
                "total_chunks": len(chunks),
            }

            return {
                "metadata":       sanitation_payload.get("metadata", {}),
                "filter_report":  sanitation_payload.get("filter_report", {}),
                "chunking_config": chunking_config,
                "chunks":         chunks,
            }

        except ValueError:
            # Re-raise ValueErrors directly — intentional validation signals
            raise

        except Exception as e:
            raise RuntimeError(
                f"Node 3 Chunking failed for '{source_file}': "
                f"{type(e).__name__}: {str(e)}"
            ) from e