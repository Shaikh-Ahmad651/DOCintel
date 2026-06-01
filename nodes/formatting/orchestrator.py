# nodes/formatting/orchestrator.py

import asyncio
import logging
import time
from typing import Any, Dict

from contracts.pipeline_schemas import ExtractionResult, PipelineOutput
from nodes.formatting.formatter import OutputFormatter

logger = logging.getLogger(__name__)


class FormattingOrchestrator:
    """
    The Manager for Node 5 — Formatting.

    Receives the ExtractionResult from Node 4 and the full pipeline
    context from pipeline_manager.py, formats the output into the
    user's selected format, and returns a complete PipelineOutput
    ready for app.py to display.

    Acts as the sync/async bridge for formatter.py — same pattern
    as ExtractionOrchestrator does for llm_engine.py.

    What comes IN:
        - extraction_result (ExtractionResult): Validated findings from Node 4
        - pipeline_context (Dict):              Full metadata accumulated across
                                                all nodes (metadata, filter_report,
                                                chunking_config, stats, selected_format)

    What goes OUT (to pipeline_manager.py → app.py):
        PipelineOutput (Pydantic model) containing:
            - extraction result
            - selected format
            - formatted output string
            - all pipeline statistics
            - document metadata
            - audit trails from Node 2 and Node 3
    """

    def __init__(self) -> None:
        # Instantiate OutputFormatter once — validates API key on init
        self._formatter = OutputFormatter()

    def process(
        self,
        extraction_result: ExtractionResult,
        pipeline_context:  Dict[str, Any],
    ) -> PipelineOutput:
        """
        Executes the full Node 5 formatting workflow.

        Args:
            extraction_result (ExtractionResult): Validated findings from Node 4.
            pipeline_context (Dict): Must contain:
                - selected_format (str):             User's chosen format from UI
                - metadata (dict):                   Document metadata from Node 1
                - filter_report (dict):              Audit trail from Node 2
                - chunking_config (dict):            Settings from Node 3
                - total_chunks (int):                Total chunks produced by Node 3
                - processing_time_seconds (float):   Wall-clock time for full pipeline

        Returns:
            PipelineOutput: Complete Pydantic-validated pipeline result.

        Raises:
            ValueError:   If selected_format is missing or unsupported.
            RuntimeError: If Gemini formatting call fails.
        """
        selected_format = pipeline_context.get("selected_format", "").strip()
        source_file     = pipeline_context.get("metadata", {}).get("source_file", "unknown")

        logger.info(
            f"Node 5 Formatting Orchestrator triggered — "
            f"format: '{selected_format}' for '{source_file}'"
        )

        # ── GUARD: selected_format must be present ─────────────────────────
        if not selected_format:
            raise ValueError(
                "Formatting Error: 'selected_format' is missing from pipeline_context. "
                "Ensure app.py passes the user's format selection through the pipeline."
            )

        # ── ASYNC BRIDGE ───────────────────────────────────────────────────
        # formatter.py is async — bridge to sync context here
        # exactly as ExtractionOrchestrator does for llm_engine.py
        t0 = time.perf_counter()

        try:
            formatted_output = asyncio.run(
                self._formatter.format_async(
                    extraction=extraction_result,
                    selected_format=selected_format,
                )
            )
        except RuntimeError as e:
            if "cannot be called when another event loop is running" in str(e):
                logger.warning(
                    "asyncio.run() failed — existing event loop detected. "
                    "Falling back to nest_asyncio."
                )
                try:
                    import nest_asyncio  # type: ignore
                    nest_asyncio.apply()
                    loop = asyncio.get_event_loop()
                    formatted_output = loop.run_until_complete(
                        self._formatter.format_async(
                            extraction=extraction_result,
                            selected_format=selected_format,
                        )
                    )
                except ImportError:
                    raise RuntimeError(
                        "Formatting Error: An existing event loop is running and "
                        "'nest_asyncio' is not installed. Run: pip install nest_asyncio"
                    ) from e
            else:
                raise

        elapsed = round(time.perf_counter() - t0, 3)
        logger.info(f"Formatting complete in {elapsed}s.")

        # ── EXTRACT PIPELINE CONTEXT ───────────────────────────────────────
        # Pull all accumulated metadata from the context dict
        metadata         = pipeline_context.get("metadata", {})
        filter_report    = pipeline_context.get("filter_report", None)
        chunking_config  = pipeline_context.get("chunking_config", None)
        total_chunks     = pipeline_context.get("total_chunks", 0)
        processing_time  = pipeline_context.get("processing_time_seconds", 0.0)

        # Pages kept — read from filter_report if available
        pages_kept = 0
        if filter_report and "stats" in filter_report:
            pages_kept = filter_report["stats"].get("kept_page_count", 0)

        # ── ASSEMBLE PIPELINE OUTPUT ───────────────────────────────────────
        # PipelineOutput is the final Pydantic model that app.py receives.
        # It carries everything the UI needs — findings, stats, metadata,
        # formatted output string, and the full audit trail.
        pipeline_output = PipelineOutput(
            extraction               = extraction_result,
            selected_format          = selected_format,
            formatted_output         = formatted_output, # FIXED: Passed directly into the constructor
            total_pages              = metadata.get("total_pages", 0),
            pages_kept               = pages_kept,
            total_chunks             = total_chunks,
            processing_time_seconds  = processing_time,
            source_file              = metadata.get("source_file", "unknown"),
            author                   = metadata.get("author", "Unknown"),
            creation_date            = metadata.get("creation_date", "Unknown"),
            filter_report            = filter_report,
            chunking_config          = chunking_config,
        )

        logger.info(
            f"Node 5 complete — "
            f"{len(extraction_result.findings)} finding(s) formatted as '{selected_format}'."
        )

        # FIXED: Removed the dynamic attribute assignment 
        # (pipeline_output.formatted_output = formatted_output)

        return pipeline_output