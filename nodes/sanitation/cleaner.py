# nodes/sanitation/cleaner.py

import re
import logging
from collections import Counter
from typing import Dict, Set

logger = logging.getLogger(__name__)

# ── REGEX PATTERNS ─────────────────────────────────────────────────────────────
_PAGE_NUMBER_RE = re.compile(
    r"^\s*(-\s*)?\b(page\s*)?\d+(\s*of\s*\d+)?(\s*-)?\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MULTI_BLANK_LINE_RE = re.compile(r"\n{3,}")
_TRAILING_WHITESPACE_RE = re.compile(r"[ \t]+$", re.MULTILINE)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REPEATED_SYMBOL_RE = re.compile(r"([.\-=_*~#])\1{3,}")

_BOILERPLATE_THRESHOLD = 0.6
# Minimum pages required to safely calculate cross-page boilerplate
_MIN_PAGES_FOR_ANALYSIS = 3 

class TextCleaner:
    """
    Node 2 Component: The Boilerplate Stripper and Text Normaliser.
    Completely thread-safe execution.
    """

    def __init__(self, boilerplate_threshold: float = _BOILERPLATE_THRESHOLD) -> None:
        self.boilerplate_threshold = boilerplate_threshold

    # ── PUBLIC API ─────────────────────────────────────────────────────────────

    def clean(self, pages: Dict[str, dict]) -> Dict[str, dict]:
        if not pages:
            logger.warning("TextCleaner received an empty pages dictionary.")
            return pages

        processable = {
            key: data for key, data in pages.items()
            if not data.get("is_empty") and not data.get("requires_ocr")
        }

        logger.info(f"TextCleaner: {len(processable)} processable pages out of {len(pages)} total.")

        if not processable:
            logger.warning("No processable pages found — all pages are blank or scanned.")
            return pages

        # ── PASS 1: DETECT BOILERPLATE ─────────────────────────────────────
        # Boilerplate is now a local variable, guaranteeing thread safety
        detected_boilerplate = self._detect_boilerplate(processable)

        if detected_boilerplate:
            logger.info(f"Detected {len(detected_boilerplate)} boilerplate line(s) to strip.")
        else:
            logger.info("No repeating boilerplate lines detected.")

        # ── PASS 2: CLEAN EACH PAGE ────────────────────────────────────────
        cleaned_pages = {}

        for key, data in pages.items():
            if key in processable:
                # Pass the local boilerplate set explicitly
                cleaned_text = self._clean_page(data["text"], detected_boilerplate)
                logger.debug(f"{key}: {len(data['text'])} chars → {len(cleaned_text)} chars after cleaning.")
            else:
                cleaned_text = ""

            cleaned_pages[key] = {**data, "cleaned_text": cleaned_text}

        logger.info("TextCleaner: Cleaning pass complete.")
        return cleaned_pages

    # ── PRIVATE HELPERS ────────────────────────────────────────────────────────

    def _detect_boilerplate(self, processable: Dict[str, dict]) -> Set[str]:
        total_pages = len(processable)
        
        # CRITICAL FIX: Prevent the "1-Page Nuke" data loss bug
        if total_pages < _MIN_PAGES_FOR_ANALYSIS:
            logger.debug(f"Bypassing boilerplate detection: {total_pages} pages is below safe threshold.")
            return set()

        line_page_count: Counter = Counter()

        for data in processable.values():
            unique_lines_on_page = set(
                line.strip()
                for line in data["text"].splitlines()
                if line.strip()
            )
            for line in unique_lines_on_page:
                line_page_count[line] += 1

        threshold_count = total_pages * self.boilerplate_threshold
        
        # We also enforce a minimum length of 3 chars to prevent 
        # deleting single-character bullet points that repeat on every page
        boilerplate = {
            line
            for line, count in line_page_count.items()
            if count >= threshold_count and 3 <= len(line) < 100
        }

        return boilerplate

    def _clean_page(self, text: str, boilerplate: Set[str]) -> str:
        # 1. Strip detected boilerplate lines
        if boilerplate:
            lines = text.splitlines()
            lines = [line for line in lines if line.strip() not in boilerplate]
            text = "\n".join(lines)

        # 2. Strip floating page numbers
        text = _PAGE_NUMBER_RE.sub("", text)

        # 3. Remove non-printable control characters
        text = _CONTROL_CHARS_RE.sub("", text)

        # 4. Remove URLs
        text = _URL_RE.sub("", text)

        # 5. Collapse repeated symbol noise
        text = _REPEATED_SYMBOL_RE.sub(r"\1\1\1", text)

        # 6. Remove trailing whitespace from each line
        text = _TRAILING_WHITESPACE_RE.sub("", text)

        # 7. Collapse 3+ consecutive blank lines down to 1
        text = _MULTI_BLANK_LINE_RE.sub("\n", text)

        return text.strip()