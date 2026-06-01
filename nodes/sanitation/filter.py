# nodes/sanitation/filter.py

import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

class PageFilter:
    """
    Node 2 Component: The Bouncer.
    Scans the raw payload, drops invalid pages, and attaches an audit 
    trail to the payload so downstream nodes know exactly what was removed.
    """
    
    @staticmethod
    def apply(parsed_payload: Dict[str, Any]) -> Dict[str, Any]:
        """
        Filters the payload and returns a cleanly repackaged dictionary with a filter_report.
        """
        logger.info("Node 2: Initiating empty page filtering...")
        
        original_pages = parsed_payload.get("pages", {})
        
        # 1. STRICT PAYLOAD VALIDATION
        if not isinstance(original_pages, dict):
            raise TypeError("Sanitation Error: 'pages' payload must be a dictionary.")
            
        filtered_pages = {}
        dropped_pages_audit = []
        dropped_blank = 0
        dropped_scan = 0
        
        for page_key, page_data in original_pages.items():
            # Extract flags cleanly
            requires_ocr = page_data.get("requires_ocr", False)
            is_empty = page_data.get("is_empty", False)
            
            # 2. LOGIC REORDER: Catch OCR first
            if requires_ocr:
                dropped_scan += 1
                dropped_pages_audit.append({"page": page_key, "reason": "requires_ocr"})
                logger.warning(
                    f"Filter dropped '{page_key}': Scanned image page — "
                    f"OCR not yet supported. Content from this page will be missing."
                )
                continue
                
            # Then catch truly blank pages
            if is_empty:
                dropped_blank += 1
                dropped_pages_audit.append({"page": page_key, "reason": "blank"})
                logger.debug(f"Filter dropped '{page_key}': Page is completely blank.")
                continue
                
            # Passes all checks
            filtered_pages[page_key] = page_data
            
        total_dropped = dropped_blank + dropped_scan
        
        if not filtered_pages:
            logger.warning(
                "All pages were dropped. The document may be entirely scanned or blank. "
                "No content available for processing."
            )
            
        logger.info(
            f"Filtering complete. Dropped {total_dropped} dead pages. "
            f"Passing {len(filtered_pages)} pages to the Cleaner."
        )
        
        # 3. THE AUDIT TRAIL: Repackage with full visibility
        return {
            "metadata": parsed_payload.get("metadata", {}),
            "filter_report": {
                "stats": {
                    "original_page_count": len(original_pages),
                    "kept_page_count": len(filtered_pages),
                    "dropped_blank": dropped_blank,
                    "dropped_scan": dropped_scan,
                    "total_dropped": total_dropped
                },
                "dropped_pages": dropped_pages_audit
            },
            "pages": filtered_pages
        }