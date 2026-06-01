# nodes/extraction/llm_engine.py

import json
import logging
import os
import time
from typing import Any, Dict, List

import google.generativeai as genai
from dotenv import load_dotenv
from pydantic import ValidationError

from contracts.pipeline_schemas import ExtractionResult, Finding
from nodes.extraction.prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)

# ── LOAD ENVIRONMENT VARIABLES ────────────────────────────────────────────────
# Loads .env file from project root automatically.
# Must be called before any os.getenv() calls.
load_dotenv()


# ── RATE LIMIT SETTINGS ───────────────────────────────────────────────────────
# Read from .env with safe fallbacks so the engine works even if
# the variables are missing from .env
MAX_REQUESTS_PER_MINUTE = int(os.getenv("MAX_REQUESTS_PER_MINUTE", 14))
RETRY_WAIT_SECONDS      = int(os.getenv("RETRY_WAIT_SECONDS",      5))
MAX_RETRIES             = int(os.getenv("MAX_RETRIES",             3))

# Minimum seconds between API calls to stay under rate limit.
# e.g. 14 requests/min = one call every 4.3 seconds minimum.
_MIN_SECONDS_BETWEEN_CALLS = 60.0 / MAX_REQUESTS_PER_MINUTE


class LLMEngine:
    """
    Node 4 Component: The Gemini API Caller.

    Responsibilities:
        - Loads the Gemini API key and model name from .env
        - Builds the prompt via PromptBuilder
        - Sends a single API call with all chunks (single-call strategy)
        - Enforces rate limiting between calls
        - Retries on transient API failures with exponential backoff
        - Strips markdown fences from Gemini's response (common Gemini habit)
        - Validates and parses the response into an ExtractionResult via Pydantic
        - Returns a clean ExtractionResult object — never raw text

    Single-call strategy:
        All chunks are sent in one prompt. Gemini 3.5 Flash has a 1M token
        context window — a 300-page document (~150k tokens) fits comfortably.
        This avoids 600 sequential API calls which would take 40+ minutes
        and guaranteed hit free tier rate limits.
    """

    def __init__(self) -> None:
        # ── LOAD AND VALIDATE API KEY ──────────────────────────────────────
        api_key = os.getenv("GEMINI_API_KEY", "").strip()

        if not api_key or api_key == "your_gemini_api_key_here":
            raise EnvironmentError(
                "Extraction Error: GEMINI_API_KEY is not set in your .env file. "
                "Get a free key at https://aistudio.google.com/app/apikey "
                "and add it to your .env file."
            )

        # ── LOAD MODEL NAME ────────────────────────────────────────────────
        self.model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip()

        # ── CONFIGURE GEMINI CLIENT ────────────────────────────────────────
        genai.configure(api_key=api_key)
        self._model = genai.GenerativeModel(self.model_name)

        # Track last call time for rate limiting
        self._last_call_time: float = 0.0

        logger.info(f"LLMEngine initialised — model: {self.model_name}")

    # ── PUBLIC API ─────────────────────────────────────────────────────────────

    def extract(
        self,
        chunks:       List[Dict[str, Any]],
        user_query:   str,
        system_instructions: str = (
            "You are a precise document intelligence extractor. "
            "You extract specific information from documents accurately and honestly. "
            "You never fabricate information. You always cite your sources."
        ),
    ) -> ExtractionResult:
        """
        Runs the full extraction workflow: build prompt → call Gemini → validate response.

        Args:
            chunks (List[Dict]):         Flat chunks list from Node 3.
            user_query (str):            The user's extraction query from the UI.
            system_instructions (str):   System persona sent to Gemini.

        Returns:
            ExtractionResult: Pydantic-validated extraction result.
                              findings list may be empty — that is valid.

        Raises:
            EnvironmentError:  If API key is missing or invalid.
            ValueError:        If prompt building fails or response cannot be parsed.
            RuntimeError:      If all retries are exhausted.
        """

        # ── STEP 1: BUILD PROMPT ───────────────────────────────────────────
        logger.info(f"Building prompt for {len(chunks)} chunks...")
        prompt = PromptBuilder.build_mega_prompt(
            chunks=chunks,
            user_query=user_query,
            system_instructions=system_instructions,
        )

        # ── STEP 2: CALL GEMINI WITH RETRY LOGIC ──────────────────────────
        raw_response = self._call_with_retry(prompt)

        # ── STEP 3: CLEAN RESPONSE ─────────────────────────────────────────
        # Gemini frequently wraps JSON in ```json ... ``` markdown fences
        # even when explicitly told not to. Strip them before parsing.
        cleaned_response = self._strip_markdown_fences(raw_response)

        # ── STEP 4: PARSE AND VALIDATE ─────────────────────────────────────
        extraction_result = self._parse_and_validate(cleaned_response, user_query)

        logger.info(
            f"Extraction complete — "
            f"{len(extraction_result.findings)} finding(s) extracted."
        )

        return extraction_result

    # ── PRIVATE HELPERS ────────────────────────────────────────────────────────

    def _call_with_retry(self, prompt: str) -> str:
        """
        Sends the prompt to Gemini with rate limiting and exponential backoff retry.

        Rate limiting:
            Enforces a minimum gap between calls to stay under the free tier
            limit of 15 requests/minute. Sleeps if called too soon after the last call.

        Retry logic:
            On transient failures (network errors, 429 rate limit responses),
            waits RETRY_WAIT_SECONDS * attempt before retrying.
            Raises RuntimeError after MAX_RETRIES exhausted.

        Args:
            prompt (str): The fully assembled prompt string.

        Returns:
            str: Raw text response from Gemini.

        Raises:
            RuntimeError: If all retries are exhausted.
        """
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                # ── RATE LIMIT ENFORCEMENT ─────────────────────────────────
                # Calculate how long since the last API call.
                # If not enough time has passed, sleep the difference.
                elapsed = time.time() - self._last_call_time
                if elapsed < _MIN_SECONDS_BETWEEN_CALLS:
                    sleep_time = _MIN_SECONDS_BETWEEN_CALLS - elapsed
                    logger.debug(f"Rate limiter sleeping {sleep_time:.2f}s before API call.")
                    time.sleep(sleep_time)

                logger.info(
                    f"Calling Gemini API (attempt {attempt}/{MAX_RETRIES}) — "
                    f"model: {self.model_name}"
                )

                # ── API CALL ───────────────────────────────────────────────
                self._last_call_time = time.time()
                response = self._model.generate_content(prompt)

                # Extract text from the response object
                raw_text = response.text

                if not raw_text or not raw_text.strip():
                    raise ValueError(
                        "Gemini returned an empty response. "
                        "The document may be too long or the prompt malformed."
                    )

                logger.info("Gemini API responded successfully.")
                return raw_text

            except Exception as e:
                error_type = type(e).__name__
                logger.warning(
                    f"API call attempt {attempt}/{MAX_RETRIES} failed: "
                    f"{error_type}: {str(e)}"
                )

                # If this was the last attempt, stop retrying and raise
                if attempt == MAX_RETRIES:
                    raise RuntimeError(
                        f"Extraction Error: All {MAX_RETRIES} Gemini API attempts failed. "
                        f"Last error: {error_type}: {str(e)}"
                    ) from e

                # Exponential backoff — wait longer with each retry
                wait = RETRY_WAIT_SECONDS * attempt
                logger.info(f"Retrying in {wait}s...")
                time.sleep(wait)

    @staticmethod
    def _strip_markdown_fences(text: str) -> str:
        """
        Removes markdown code fences that Gemini adds despite being told not to.

        Handles these common Gemini response patterns:
            ```json { ... } ```
            ```{ ... }```
            ` { ... } `

        Args:
            text (str): Raw response text from Gemini.

        Returns:
            str: Clean text with fences removed.
        """
        stripped = text.strip()

        # Remove ```json ... ``` fences
        if stripped.startswith("```json"):
            stripped = stripped[7:]
        elif stripped.startswith("```"):
            stripped = stripped[3:]

        if stripped.endswith("```"):
            stripped = stripped[:-3]

        return stripped.strip()

    @staticmethod
    def _parse_and_validate(response_text: str, user_query: str) -> ExtractionResult:
        """
        Parses Gemini's JSON response and validates it against the ExtractionResult
        Pydantic schema.

        If Gemini returns valid JSON but with wrong structure, Pydantic raises
        ValidationError — caught here and re-raised as ValueError with a clear message.

        If Gemini returns completely invalid JSON, json.JSONDecodeError is caught
        and re-raised as ValueError.

        Args:
            response_text (str): Cleaned response text from Gemini.
            user_query (str):    Original user query — used as fallback if Gemini
                                 omits the query field in its response.

        Returns:
            ExtractionResult: Validated extraction result.

        Raises:
            ValueError: If the response cannot be parsed or validated.
        """
        try:
            # ── PARSE JSON ─────────────────────────────────────────────────
            parsed = json.loads(response_text)

        except json.JSONDecodeError as e:
            logger.error(
                f"Gemini response was not valid JSON.\n"
                f"Response received:\n{response_text[:500]}"
            )
            raise ValueError(
                f"Extraction Error: Gemini returned invalid JSON. "
                f"JSON parse error: {str(e)}"
            ) from e

        # ── QUERY FALLBACK ─────────────────────────────────────────────────
        # Gemini occasionally omits the query field despite instructions.
        # Use the original user query as a fallback rather than failing.
        if "query" not in parsed or not parsed["query"]:
            logger.warning(
                "Gemini omitted the 'query' field — using original user query as fallback."
            )
            parsed["query"] = user_query

        # ── PYDANTIC VALIDATION ────────────────────────────────────────────
        try:
            result = ExtractionResult(**parsed)

        except ValidationError as e:
            logger.error(
                f"Gemini response failed Pydantic validation.\n"
                f"Validation errors: {e.errors()}\n"
                f"Response received:\n{response_text[:500]}"
            )
            raise ValueError(
                f"Extraction Error: Gemini response did not match the expected schema. "
                f"Validation errors: {e.errors()}"
            ) from e

        return result