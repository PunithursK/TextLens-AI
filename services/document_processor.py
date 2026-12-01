"""
Document Processor Service shim for TextLens AI Text Detector.
"""

from document_processor import (
    ALLOWED_EXTENSIONS,
    REJECTION_ERROR_MESSAGE,
    is_allowed_extension,
    validate_document_header,
    validate_document_structure,
    validate_document,
    DocumentProcessor
)
