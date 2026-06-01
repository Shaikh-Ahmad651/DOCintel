# pipeline_manager.py

import logging
import time
from typing import Any, Dict

from contracts.pipeline_schemas import PipelineOutput
from nodes.ingestion.orchestrator import IngestionOrchestrator
from nodes.sanitation.orchestrator import SanitationOrchestrator
from nodes.chunking.orchestrator import ChunkingOrchestrator
from nodes.extraction.orchestrator import ExtractionOrchestrator
from nodes.formatting.orchestrator import FormattingOrchestrator

logger = logging.getLogger(__name__)


class PipelineManager:
    """
    The Master Conveyor Belt.

    Ties all 5 nodes together in strict sequence and passes the
    accumulated payload from one node to the next.

    This is the ONLY file that app.py talks to — it never imports
    individual node orchestrators directly. This keeps the UI layer
    completely decoupled from the pipeline internals.

    Pipeline sequence:
        Node 1 — Ingestion     (validate + parse PDF)
        Node 2 — Sanitation    (filter + clean text)
        Node 3 — Chunking      (tokenize + slice)
        Node 4 — Extraction    (build prompt + call Gemini + validate)
        Node 5 — Formatting    (format findings into selected output)

    Single entry point:
        pipeline_output = PipelineManager().run(
            uploaded_file_bytes = uploaded_file.getvalue(),
            filename            = uploaded_file.name,
            user_query          = query_input,
            selected_format     = selected_format,
        )

    What app.py gets back:
        PipelineOutput (Pydantic model) with:
            - pipeline_output.formatted_output     → display in UI
            - pipeline_output.extraction.findings  → raw findings
            - pipeline_output.total_pages          → metrics strip
            - pipeline_output.pages_kept           → metrics strip
            - pipeline_output.total_chunks         → metrics strip
            - pipeline_output.processing_time_seconds → metrics strip
            - pipeline_output.source_file          → document info
            - pipeline_output.filter_report        → audit trail
    """

    def __init__(self) -> None:
        # Instantiate all orchestrators once.
        # LLMEngine and OutputFormatter validate the API key here —
        # so if the key is missing the error surfaces immediately
        # before any file processing starts.
        logger.info("PipelineManager initialising all node orchestrators...")

        self._node1 = IngestionOrchestrator()
        self._node2 = SanitationOrchestrator()
        self._node3 = ChunkingOrchestrator()
        self._node4 = ExtractionOrchestrator()
        self._node5 = FormattingOrchestrator()

        logger.info("PipelineManager ready.")

    def run(
        self,
        uploaded_file_bytes: bytes,
        filename:            str,
        user_query:          str,
        selected_format:     str,
    ) -> PipelineOutput:
        """
        Executes the full 5-node pipeline for a single document.

        Args:
            uploaded_file_bytes (bytes): Raw bytes from Streamlit's file uploader.
                                         (uploaded_file.getvalue())
            filename (str):              Original filename from the uploader.
                                         (uploaded_file.name)
            user_query (str):            The user's extraction query from the UI.
            selected_format (str):       The export format selected by the user.
                                         Must match one of ALL_SUPPORTED_FORMATS
                                         in formatter.py.

        Returns:
            PipelineOutput: Complete validated pipeline result with formatted output.

        Raises:
            ValueError:      On invalid inputs or unsupported formats.
            EnvironmentError: If Gemini API key is missing.
            RuntimeError:    On unrecoverable pipeline failures.
        """
        pipeline_start = time.perf_counter()

        logger.info(
            f"Pipeline started — file: '{filename}' | "
            f"query: '{user_query[:60]}' | format: '{selected_format}'"
        )

        try:
            # ── NODE 1: INGESTION ──────────────────────────────────────────
            # Validates the file, extracts text, maps to page numbers.
            # Returns: { metadata, pages }
            logger.info("▸ NODE 1 — Ingestion...")
            node1_payload = self._node1.process_upload(
                uploaded_file_bytes=uploaded_file_bytes,
                filename=filename,
            )
            logger.info(
                f"  Node 1 complete — "
                f"{node1_payload['metadata']['total_pages']} pages extracted."
            )

            # ── NODE 2: SANITATION ─────────────────────────────────────────
            # Filters blank/scanned pages, strips boilerplate, cleans text.
            # Returns: { metadata, filter_report, pages (with cleaned_text) }
            logger.info("▸ NODE 2 — Sanitation...")
            node2_payload = self._node2.process(node1_payload)
            stats = node2_payload["filter_report"]["stats"]
            logger.info(
                f"  Node 2 complete — "
                f"{stats['kept_page_count']} pages kept, "
                f"{stats['total_dropped']} dropped."
            )

            # ── NODE 3: CHUNKING ───────────────────────────────────────────
            # Tokenizes cleaned text, slices into overlapping chunks.
            # Returns: { metadata, filter_report, chunking_config, chunks }
            logger.info("▸ NODE 3 — Chunking...")
            node3_payload = self._node3.process(node2_payload)
            logger.info(
                f"  Node 3 complete — "
                f"{node3_payload['chunking_config']['total_chunks']} chunks created."
            )

            # ── NODE 4: EXTRACTION ─────────────────────────────────────────
            # Builds prompt, calls Gemini, validates response via Pydantic.
            # Returns: ExtractionResult (findings + query)
            logger.info("▸ NODE 4 — AI Extraction...")
            extraction_result = self._node4.process(
                chunking_payload=node3_payload,
                user_query=user_query,
            )
            logger.info(
                f"  Node 4 complete — "
                f"{len(extraction_result.findings)} finding(s) extracted."
            )

            # ── ASSEMBLE PIPELINE CONTEXT FOR NODE 5 ──────────────────────
            # Collect all accumulated metadata from Nodes 1-3 plus the
            # selected_format from app.py into one context dict for Node 5.
            # This is where selected_format joins the payload — as flagged
            # at the start of the project.
            total_elapsed = round(time.perf_counter() - pipeline_start, 3)

            pipeline_context: Dict[str, Any] = {
                "selected_format":         selected_format,
                "metadata":                node3_payload.get("metadata", {}),
                "filter_report":           node3_payload.get("filter_report", {}),
                "chunking_config":         node3_payload.get("chunking_config", {}),
                "total_chunks":            node3_payload["chunking_config"]["total_chunks"],
                "processing_time_seconds": total_elapsed,
            }

            # ── NODE 5: FORMATTING ─────────────────────────────────────────
            # Formats findings into the user's selected output format.
            # Returns: PipelineOutput (complete final result)
            logger.info("▸ NODE 5 — Formatting...")
            pipeline_output = self._node5.process(
                extraction_result=extraction_result,
                pipeline_context=pipeline_context,
            )

            final_elapsed = round(time.perf_counter() - pipeline_start, 3)
            logger.info(
                f"Pipeline complete — "
                f"{len(extraction_result.findings)} finding(s) | "
                f"{final_elapsed}s total."
            )

            return pipeline_output

        except (ValueError, EnvironmentError):
            # Re-raise known intentional errors directly —
            # app.py catches these and displays them to the user
            raise

        except Exception as e:
            # Wrap unexpected errors with full context
            raise RuntimeError(
                f"Pipeline failed for '{filename}': "
                f"{type(e).__name__}: {str(e)}"
            ) from e