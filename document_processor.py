"""
Document Processor for TextLens AI Text Detector.
Performs strict file format validation and text extraction for PDF and DOCX files.
Rejects any non-PDF/DOCX or spoofed file format with exact standard error message:
"File format not supported. Please upload a PDF or DOCX file."
"""

import os
import io
import zipfile
from typing import Dict, List, Any, Optional, Tuple, Union
import pymupdf
import docx

from services.document_extractor import DocumentExtractor

ALLOWED_EXTENSIONS = {"pdf", "docx"}
REJECTION_ERROR_MESSAGE = "File format not supported. Please upload a PDF or DOCX file."


def is_allowed_extension(filename: str) -> bool:
    """Checks whether the filename has a supported extension (.pdf or .docx)."""
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in ALLOWED_EXTENSIONS


def validate_document_header(header_bytes: bytes, extension: str) -> bool:
    """
    Verifies magic byte signatures:
    - PDF: must contain %PDF- in the header
    - DOCX: must begin with ZIP local file header PK\x03\x04
    """
    ext = extension.lower().lstrip(".")
    if ext == "pdf":
        return b"%PDF-" in header_bytes[:1024]
    elif ext == "docx":
        return header_bytes.startswith(b"PK\x03\x04")
    return False


def validate_document_structure(file_path: str, extension: str) -> bool:
    """
    Performs deep format structure verification:
    - PDF: Verifies file can be parsed by PyMuPDF without error
    - DOCX: Verifies file is a genuine OpenXML Word document containing word/ or [Content_Types].xml
    """
    ext = extension.lower().lstrip(".")
    if ext == "pdf":
        try:
            doc = pymupdf.open(file_path)
            _ = len(doc)
            doc.close()
            return True
        except Exception:
            return False
    elif ext == "docx":
        try:
            if not zipfile.is_zipfile(file_path):
                return False
            with zipfile.ZipFile(file_path, "r") as zf:
                namelist = zf.namelist()
                return any(n.startswith("word/") for n in namelist) or "[Content_Types].xml" in namelist
        except Exception:
            return False
    return False


def validate_document(
    file_or_path: Union[str, bytes, io.BytesIO, Any],
    filename: Optional[str] = None
) -> Tuple[bool, Optional[str]]:
    """
    Performs end-to-end strict validation:
    1. Checks allowed extension (.pdf, .docx only)
    2. Checks magic bytes / file header
    3. Deep-checks internal file structure
    Returns (True, None) if genuine and supported; otherwise (False, REJECTION_ERROR_MESSAGE).
    """
    actual_filename = filename
    if actual_filename is None:
        if isinstance(file_or_path, str):
            actual_filename = os.path.basename(file_or_path)
        elif hasattr(file_or_path, "filename"):
            actual_filename = file_or_path.filename
        else:
            return False, REJECTION_ERROR_MESSAGE

    if not is_allowed_extension(actual_filename):
        return False, REJECTION_ERROR_MESSAGE

    ext = actual_filename.rsplit(".", 1)[1].lower()

    # Read header bytes
    header_bytes = b""
    if isinstance(file_or_path, str):
        if not os.path.exists(file_or_path):
            return False, REJECTION_ERROR_MESSAGE
        try:
            with open(file_or_path, "rb") as f:
                header_bytes = f.read(2048)
        except Exception:
            return False, REJECTION_ERROR_MESSAGE
    elif hasattr(file_or_path, "read"):
        current_pos = 0
        if hasattr(file_or_path, "tell"):
            try:
                current_pos = file_or_path.tell()
            except Exception:
                current_pos = 0
        header_bytes = file_or_path.read(2048)
        if hasattr(file_or_path, "seek"):
            file_or_path.seek(current_pos)
    elif isinstance(file_or_path, (bytes, bytearray)):
        header_bytes = bytes(file_or_path[:2048])
    else:
        return False, REJECTION_ERROR_MESSAGE

    if not validate_document_header(header_bytes, ext):
        return False, REJECTION_ERROR_MESSAGE

    # Deep structure verification if file path exists or stream
    if isinstance(file_or_path, str):
        if not validate_document_structure(file_or_path, ext):
            return False, REJECTION_ERROR_MESSAGE
    elif isinstance(file_or_path, (bytes, bytearray)):
        stream = io.BytesIO(file_or_path)
        if ext == "pdf":
            try:
                doc = pymupdf.open(stream=stream, filetype="pdf")
                _ = len(doc)
                doc.close()
            except Exception:
                return False, REJECTION_ERROR_MESSAGE
        elif ext == "docx":
            try:
                if not zipfile.is_zipfile(stream):
                    return False, REJECTION_ERROR_MESSAGE
                with zipfile.ZipFile(stream, "r") as zf:
                    namelist = zf.namelist()
                    if not (any(n.startswith("word/") for n in namelist) or "[Content_Types].xml" in namelist):
                        return False, REJECTION_ERROR_MESSAGE
            except Exception:
                return False, REJECTION_ERROR_MESSAGE
    elif hasattr(file_or_path, "read") and hasattr(file_or_path, "seek"):
        current_pos = 0
        try:
            current_pos = file_or_path.tell()
        except Exception:
            pass
        if ext == "pdf":
            try:
                doc = pymupdf.open(stream=file_or_path, filetype="pdf")
                _ = len(doc)
                doc.close()
                file_or_path.seek(current_pos)
            except Exception:
                file_or_path.seek(current_pos)
                return False, REJECTION_ERROR_MESSAGE
        elif ext == "docx":
            try:
                if not zipfile.is_zipfile(file_or_path):
                    file_or_path.seek(current_pos)
                    return False, REJECTION_ERROR_MESSAGE
                with zipfile.ZipFile(file_or_path, "r") as zf:
                    namelist = zf.namelist()
                    if not (any(n.startswith("word/") for n in namelist) or "[Content_Types].xml" in namelist):
                        file_or_path.seek(current_pos)
                        return False, REJECTION_ERROR_MESSAGE
                file_or_path.seek(current_pos)
            except Exception:
                file_or_path.seek(current_pos)
                return False, REJECTION_ERROR_MESSAGE

    return True, None


class DocumentProcessor:
    """
    High-level document processor providing strict validation and extraction.
    """
    def __init__(self, upload_folder: str = "uploads"):
        self.upload_folder = upload_folder
        self.extractor = DocumentExtractor(upload_folder=upload_folder)

    def validate_file(self, file_or_path: Any, filename: Optional[str] = None) -> Tuple[bool, Optional[str]]:
        return validate_document(file_or_path, filename=filename)

    def extract_document(self, file_path: str) -> Dict[str, Any]:
        valid, err = validate_document(file_path)
        if not valid:
            return {
                "success": False,
                "filename": os.path.basename(file_path),
                "error": err or REJECTION_ERROR_MESSAGE,
                "warnings": [err or REJECTION_ERROR_MESSAGE]
            }
        return self.extractor.extract_document(file_path)

    def extract_pdf(self, file_path: str) -> Dict[str, Any]:
        return self.extractor.extract_pdf(file_path)

    def extract_docx(self, file_path: str) -> Dict[str, Any]:
        return self.extractor.extract_docx(file_path)
