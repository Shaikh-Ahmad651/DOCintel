# nodes/ingestion/parser.py

import logging
import re
from datetime import datetime
from pathlib import Path
from pydantic import BaseModel, Field

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)

# ── STRICT RUNTIME TYPE ENFORCEMENT (PYDANTIC) ──────────────────────────────
# Pydantic validates the data at runtime, guaranteeing the Orchestrator 
# will never receive a None value or an unexpected data type.

class PageData(BaseModel):
    text: str
    is_empty: bool
    requires_ocr: bool

class DocumentMetadata(BaseModel):
    source_file: str
    total_pages: int
    author: str = "Unknown"
    creation_date: str = "Unknown"
    creator_software: str = "Unknown"

class ParsedPayload(BaseModel):
    metadata: DocumentMetadata
    pages: dict[str, PageData]


class PDFParser:
    """
    Node 1 Component: The Text Extractor.
    Extracts text page-by-page while capturing rich metadata, 
    flagging scanned images for OCR, and strictly validating data shapes.
    """

    @staticmethod
    def _parse_pdf_date(date_str: str) -> str:
        """
        Converts raw PDF dates (e.g., D:20231014153045+05'30') 
        to human-readable ISO strings (2023-10-14 15:30:45).
        """
        if not date_str or not str(date_str).startswith("D:"):
            return date_str or "Unknown"
        
        # Extract the 14-digit timestamp YYYYMMDDHHMMSS
        match = re.search(r"D:(\d{14})", str(date_str))
        if match:
            try:
                dt_obj = datetime.strptime(match.group(1), "%Y%m%d%H%M%S")
                return dt_obj.strftime("%Y-%m-%d %H:%M:%S")
            except ValueError:
                pass
        
        # Fallback: just strip the D: if parsing fails
        return str(date_str).replace("D:", "")

    @staticmethod
    def extract_text(file_path: str) -> dict:
        """
        Extracts the text and returns a strictly validated dictionary.
        """
        source_filename = Path(file_path).name

        try:
            with fitz.open(file_path) as document:
                logger.info(f"Opened '{source_filename}' — {len(document)} pages detected.")

                raw_meta = document.metadata
                raw_date = raw_meta.get("creationDate", "")
                
                # Build the initial Python dictionary
                raw_payload = {
                    "metadata": {
                        "source_file": source_filename,
                        "total_pages": len(document),
                        "author": raw_meta.get("author", "Unknown") or "Unknown",
                        "creation_date": PDFParser._parse_pdf_date(raw_date),
                        "creator_software": raw_meta.get("creator", "Unknown") or "Unknown",
                    },
                    "pages": {},
                }

                for page_num in range(len(document)):
                    page = document.load_page(page_num)
                    raw_text = page.get_text("text").strip()
                    
                    image_list = page.get_images()
                    is_truly_empty = (len(raw_text) == 0) and (len(image_list) == 0)
                    needs_ocr = (len(raw_text) == 0) and (len(image_list) > 0)

                    human_page_number = page_num + 1
                    page_key = f"page_{human_page_number}"

                    raw_payload["pages"][page_key] = {
                        "text": raw_text,
                        "is_empty": is_truly_empty,
                        "requires_ocr": needs_ocr,
                    }

                    if is_truly_empty:
                        logger.warning(f"Page {human_page_number} is completely blank.")
                    elif needs_ocr:
                        # ISSUE 1 FIXED: Clear warning that OCR is a future feature
                        logger.warning(
                            f"Page {human_page_number} is an image/scan. OCR required. "
                            f"[FUTURE FEATURE]: Pipeline currently lacks OCR capabilities; this page will return empty text."
                        )

                logger.info(f"Parsing complete — '{source_filename}'.")
                
                # ISSUE 3 FIXED: Pass the raw dict through Pydantic to enforce types
                # Then return it as a standard dictionary for the Orchestrator
                validated_payload = ParsedPayload(**raw_payload)
                return validated_payload.model_dump()

        except Exception as e:
            # ISSUE 5 FIXED: Preserve the original exception type for better debugging
            raise ValueError(f"Failed to parse PDF '{source_filename}': {type(e).__name__}: {str(e)}") from e


# ── ISOLATED TEST BLOCK ──────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s - %(levelname)s - %(message)s")
    
    # ISSUE 4 FIXED: Bulletproof path resolution relative to this file
    test_path = Path(__file__).parent.parent.parent / "test.pdf"
    
    try:
        if test_path.exists():
            result = PDFParser.extract_text(str(test_path))
            logger.debug(f"Rich Metadata: {result['metadata']}")
            
            # Print page 1 status safely
            if "page_1" in result["pages"]:
                logger.debug(f"Page 1 Needs OCR? {result['pages']['page_1']['requires_ocr']}")
        else:
            logger.error(f"Please place a test.pdf at {test_path} to run the isolated test.")
    except Exception as e:
        logger.error(f"FAILED: {e}")