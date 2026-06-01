# nodes/sanitation/orchestrator.py

import logging
from typing import Any, Dict

from nodes.sanitation.filter import PageFilter
from nodes.sanitation.cleaner import TextCleaner

logger = logging.getLogger(__name__)


class SanitationOrchestrator:
    """
    The Manager for Node 2 — Sanitation.

    Receives the raw parsed payload from Node 1 (IngestionOrchestrator)
    and returns a fully sanitised payload ready for Node 3 (Chunking).

    Execution order is strict and intentional:
        Step 1 — Filter first (PageFilter)
            Drop blank and scanned pages BEFORE cleaning.
            No point running regex on pages that will never be used.

        Step 2 — Clean second (TextCleaner)
            Strip boilerplate, page numbers, URLs, and noise from
            the pages that survived the filter.

    What comes IN (from Node 1 IngestionOrchestrator):
        {
            "metadata": { source_file, total_pages, author, ... },
            "pages": {
                "page_1": { "text": "...", "is_empty": False, "requires_ocr": False },
                ...
            }
        }

    What goes OUT (to Node 3 ChunkingOrchestrator via pipeline_manager.py):
        {
            "metadata": { ...same as Node 1... },
            "filter_report": {
                "stats": { original_page_count, kept_page_count, dropped_blank, dropped_scan, total_dropped },
                "dropped_pages": [ { "page": "page_3", "reason": "requires_ocr" }, ... ]
            },
            "pages": {
                "page_1": {
                    "text": "...",          # Raw text — preserved, never modified
                    "cleaned_text": "...",  # Cleaned text — what Node 3 will use
                    "is_empty": False,
                    "requires_ocr": False
                },
                ...
            }
        }
    """

    def __init__(self, boilerplate_threshold: float = 0.6) -> None:
        """
        Args:
            boilerplate_threshold (float): Passed to TextCleaner.
                Fraction of pages a line must appear on to be
                considered boilerplate. Default 0.6 (60%).
        """
        # Instantiate both components once — reused across calls
        self._filter  = PageFilter()
        self._cleaner = TextCleaner(boilerplate_threshold=boilerplate_threshold)

    def process(self, ingestion_payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Executes the full Node 2 sanitation workflow.

        Args:
            ingestion_payload (Dict[str, Any]): The exact payload returned
                by Node 1's IngestionOrchestrator.process_upload().

        Returns:
            Dict[str, Any]: Sanitised payload with filter_report attached,
                ready to be handed to Node 3.

        Raises:
            TypeError: If the payload structure is malformed.
            RuntimeError: If sanitation fails for an unexpected reason,
                with the original exception preserved in the traceback.
        """
        source_file = ingestion_payload.get("metadata", {}).get("source_file", "unknown")
        logger.info(f"Node 2 Sanitation Orchestrator triggered for: '{source_file}'")

        # ── GUARD: Validate incoming payload structure ─────────────────────
        # Catch malformed payloads immediately before any processing starts
        if "pages" not in ingestion_payload:
            raise TypeError(
                "Sanitation Error: Incoming payload is missing the 'pages' key. "
                "Ensure Node 1 completed successfully before calling Node 2."
            )

        try:
            # ── STEP 1: FILTER ─────────────────────────────────────────────
            # Drop blank and scanned pages first.
            # PageFilter returns a new payload with filter_report attached.
            logger.info("Step 1 of 2: Running PageFilter...")
            filtered_payload = self._filter.apply(ingestion_payload)

            kept_count = filtered_payload["filter_report"]["stats"]["kept_page_count"]
            total_dropped = filtered_payload["filter_report"]["stats"]["total_dropped"]

            logger.info(
                f"Filter complete — {kept_count} pages kept, "
                f"{total_dropped} dropped."
            )

            # ── EARLY EXIT: Nothing left to clean ─────────────────────────
            # If all pages were dropped, skip cleaning entirely and return
            # the filtered payload as-is. The UI will read filter_report
            # and surface a clear message to the user.
            if kept_count == 0:
                logger.warning(
                    f"Node 2 early exit: No pages remain after filtering for "
                    f"'{source_file}'. Returning empty payload to pipeline."
                )
                return filtered_payload

            # ── STEP 2: CLEAN ──────────────────────────────────────────────
            # Run the TextCleaner on the filtered pages.
            # TextCleaner adds 'cleaned_text' to each page — raw 'text' untouched.
            logger.info("Step 2 of 2: Running TextCleaner...")
            cleaned_pages = self._cleaner.clean(filtered_payload["pages"])

            logger.info("Node 2 Sanitation complete.")

            # ── ASSEMBLE FINAL PAYLOAD ─────────────────────────────────────
            # Preserve metadata and filter_report exactly as-is.
            # Replace pages with the cleaned version.
            return {
                "metadata":      filtered_payload["metadata"],
                "filter_report": filtered_payload["filter_report"],
                "pages":         cleaned_pages,
            }

        except TypeError:
            # Re-raise TypeErrors directly — they are intentional validation signals
            raise

        except Exception as e:
            # Wrap unexpected errors with context so pipeline_manager.py
            # can surface a clean message to the UI without losing the traceback
            raise RuntimeError(
                f"Node 2 Sanitation failed for '{source_file}': "
                f"{type(e).__name__}: {str(e)}"
            ) from e


# ── ISOLATED TEST BLOCK ────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
    )

    # Simulated Node 1 output — mirrors the exact structure
    # that IngestionOrchestrator.process_upload() returns
    mock_ingestion_payload = {
        "metadata": {
            "source_file":       "annual_report_2023.pdf",
            "total_pages":       5,
            "author":            "Acme Corp",
            "creation_date":     "2023-10-14 15:30:45",
            "creator_software":  "Microsoft Word",
        },
        "pages": {
            "page_1": {
                "text": "Acme Corp Confidential\nAnnual Report 2023\n\nThis year we achieved record growth.\nRevenue reached $4.2 billion.\n\nAcme Corp Confidential",
                "is_empty":     False,
                "requires_ocr": False,
            },
            "page_2": {
                "text": "Acme Corp Confidential\n\nPage 2 of 5\n\nQ3 contributed $1.1 billion driven by APAC.\nSee www.acmecorp.com for details.\n\nAcme Corp Confidential",
                "is_empty":     False,
                "requires_ocr": False,
            },
            "page_3": {
                "text":         "",
                "is_empty":     True,
                "requires_ocr": False,
            },
            "page_4": {
                "text":         "",
                "is_empty":     False,
                "requires_ocr": True,
            },
            "page_5": {
                "text": "Acme Corp Confidential\n\nFY2024 projections estimate $4.8B to $5.1B.\n\nAcme Corp Confidential",
                "is_empty":     False,
                "requires_ocr": False,
            },
        },
    }

    orchestrator = SanitationOrchestrator()
    result = orchestrator.process(mock_ingestion_payload)

    logger.debug("\n" + "=" * 54)
    logger.debug("FILTER REPORT:")
    logger.debug(result["filter_report"])

    logger.debug("\nCLEANED PAGES:")
    for page_key, data in result["pages"].items():
        logger.debug(f"\n  {page_key}:")
        logger.debug(f"    raw text     : {data['text'][:60]!r}")
        logger.debug(f"    cleaned_text : {data['cleaned_text'][:60]!r}")