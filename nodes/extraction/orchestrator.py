import logging
import time
from typing import Any, Dict

from contracts.pipeline_schemas import ExtractionResult
from nodes.extraction.llm_engine import LLMEngine

logger = logging.getLogger(__name__)

class ExtractionOrchestrator:
    def __init__(self) -> None:
        self._engine = LLMEngine()

    def process(
        self,
        chunking_payload: Dict[str, Any],
        user_query:       str,
    ) -> ExtractionResult:
        
        source_file = chunking_payload.get("metadata", {}).get("source_file", "unknown")
        logger.info(f"Node 4 Extraction Orchestrator triggered for: '{source_file}'")

        if "chunks" not in chunking_payload:
            raise ValueError(
                "Extraction Error: Incoming payload is missing the 'chunks' key. "
                "Ensure Node 3 completed successfully before calling Node 4."
            )

        chunks = chunking_payload["chunks"]

        if not chunks:
            raise ValueError(
                f"Extraction Error: No chunks found in payload for '{source_file}'. "
                f"Node 3 may have produced no chunks."
            )

        if not user_query or not user_query.strip():
            raise ValueError(
                "Extraction Error: user_query is empty. "
                "The user must provide a query before running the pipeline."
            )

        logger.info(
            f"Passing {len(chunks)} chunks to LLMEngine "
            f"for query: '{user_query[:60]}...'"
            if len(user_query) > 60
            else f"Passing {len(chunks)} chunks to LLMEngine "
            f"for query: '{user_query}'"
        )

        t0 = time.perf_counter()

        # FIXED: Removed the asyncio bridge. Calling the synchronous extract() method directly.
        extraction_result = self._engine.extract(
            chunks=chunks,
            user_query=user_query,
        )

        elapsed = round(time.perf_counter() - t0, 3)

        logger.info(
            f"Node 4 Extraction complete — "
            f"{len(extraction_result.findings)} finding(s) in {elapsed}s."
        )

        return extraction_result