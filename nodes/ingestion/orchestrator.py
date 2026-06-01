# nodes/ingestion/orchestrator.py

import logging
import tempfile
from pathlib import Path
from typing import Any

# Import the internal Node 1 components (using the corrected folder name)
from nodes.ingestion.validator import validate_file
from nodes.ingestion.parser import PDFParser

logger = logging.getLogger(__name__)

class IngestionOrchestrator:
    """
    The Manager for Node 1.
    Handles thread-safe temporary file lifecycles, triggers security validation,
    executes the parsing, and returns a strictly typed payload to the main app.
    """
    
    @staticmethod
    def process_upload(uploaded_file_bytes: bytes, filename: str) -> dict[str, Any]:
        """
        Executes the full ingestion workflow safely and concurrently.
        """
        logger.info(f"Node 1 Orchestrator triggered for: '{filename}'")
        
        # 1. PRE-VALIDATION: Prevent disk I/O for entirely wrong file types
        if not filename.lower().endswith(".pdf"):
            raise ValueError("Ingestion Error: Only PDF files are allowed.")
            
        # Initialize temp_path so the finally block doesn't crash if an error occurs early
        temp_path = None
        
        try:
            # 2. THREAD-SAFE FILE CREATION
            # tempfile guarantees unique, collision-proof filenames for concurrent users
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
                temp_file.write(uploaded_file_bytes)
                temp_path = Path(temp_file.name)
            
            # 3. SECURITY VALIDATION PHASE
            logger.info("Phase 1: Validating document security and integrity...")
            validated_path = validate_file(str(temp_path)) 
            
            # 4. PARSING PHASE
            logger.info("Phase 2: Extracting text and metadata...")
            parsed_payload = PDFParser.extract_text(str(validated_path))
            
            logger.info("Node 1 Ingestion Pipeline Complete.")
            return parsed_payload
            
        except Exception as e:
            # 5. ERROR CAPTURE: Log the full traceback before bubbling it up to the UI
            logger.exception(f"Ingestion failed for '{filename}': {e}")
            raise
            
        finally:
            # 6. BULLETPROOF CLEANUP
            # Uses pathlib to silently and securely wipe the temp file
            if temp_path and temp_path.exists():
                try:
                    temp_path.unlink()
                    logger.debug(f"Securely deleted temporary file: {temp_path}")
                except Exception as cleanup_error:
                    logger.error(f"Failed to delete temp file {temp_path}: {cleanup_error}")