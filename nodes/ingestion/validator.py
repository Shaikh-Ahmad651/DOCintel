# nodes/ingestion/validator.py
import logging
from pathlib import Path

# Initialize the logger specifically for this module.
# __name__ will automatically resolve to "nodes.01_ingestion.validator" when imported elsewhere.
logger = logging.getLogger(__name__)

MAX_FILE_SIZE_MB = 15
MAX_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024

def validate_file(file_path: str) -> Path:
    """
    Verifies file existence, type, size constraints, and readability.
    Returns the absolute Path object if successful.
    """
    path = Path(file_path)
    
    # 1. Check if the path exists (handles broken symlinks natively)
    if not path.exists():
        raise FileNotFoundError(f"Ingestion Error: Target '{file_path}' does not exist.")
        
    # 2. Prevent directory injection
    if not path.is_file():
        raise ValueError(f"Ingestion Error: Target '{file_path}' is a directory or special file, not a standard file.")
        
    # 3. Strict extension enforcement
    if path.suffix.lower() != '.pdf':
        raise ValueError(f"Ingestion Error: Invalid file type '{path.suffix}'. Pipeline strictly requires .pdf")
        
    # 4. Extract size once for efficiency
    try:
        file_size_bytes = path.stat().st_size
    except PermissionError as e:
        raise PermissionError(f"Ingestion Error: Permission denied when attempting to read '{file_path}'.") from e
        
    # 5. Prevent empty file ghosts
    if file_size_bytes == 0:
        raise ValueError(f"Ingestion Error: File '{path.name}' is completely empty (0 bytes).")
        
    # 6. Enforce ceiling
    if file_size_bytes > MAX_BYTES:
        raise ValueError(f"Ingestion Error: File size ({file_size_bytes / (1024*1024):.2f}MB) exceeds {MAX_FILE_SIZE_MB}MB limit.")
        
    # 7. Replace print() with an info-level log
    logger.info(f"Success: '{path.name}' passed strict security checks.")
    
    # 8. Resolve to absolute path
    return path.resolve()

# --- ISOLATED TEST BLOCK ---
if __name__ == "__main__":
    # Configure the basic format so the logs output cleanly to the terminal during local testing
    logging.basicConfig(
        level=logging.DEBUG,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S"
    )
    
    test_target = "test1.pdf" 
    
    try:
        validated_path = validate_file(test_target)
        logger.debug(f"Absolute Path Secured: {validated_path}")
    except Exception as e:
        logger.error(f"FAILED: {e}")