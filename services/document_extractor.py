"""
Document Extractor for TextLens.
Handles complete and accurate text extraction from PDF and DOCX files.
Preserves page numbers, paragraph positions, table contents, authentic metadata, and flags warnings.
"""

import os
from typing import Dict, List, Any, Optional
import pymupdf
import docx


class DocumentExtractor:
    def __init__(self, upload_folder: str = "uploads"):
        self.upload_folder = upload_folder
        os.makedirs(self.upload_folder, exist_ok=True)

    def extract_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Extracts text from every page of a PDF document using PyMuPDF.
        Preserves page numbers, detects empty or scanned/image-only pages,
        and collects extraction diagnostics without silently skipping anything.
        """
        filename = os.path.basename(file_path)
        pages_data = []
        warnings = []
        total_extracted_words = 0
        total_extracted_chars = 0

        try:
            doc = pymupdf.open(file_path)
            num_pages = len(doc)
            raw_meta = doc.metadata or {}
            meta_author = (raw_meta.get("author") or "").strip() or None
            meta_title = (raw_meta.get("title") or "").strip() or None

            for page_idx in range(num_pages):
                page = doc[page_idx]
                page_num = page_idx + 1
                text = page.get_text("text").strip()
                page_warnings = []

                # Check if page has images but no text
                images = page.get_images()
                has_images = len(images) > 0

                if not text:
                    if has_images:
                        page_warnings.append(f"Page {page_num} contains images but no extractable text (OCR not performed).")
                    else:
                        page_warnings.append(f"Page {page_num} appears to be completely empty or blank.")

                words_count = len(text.split()) if text else 0
                chars_count = len(text)
                total_extracted_words += words_count
                total_extracted_chars += chars_count

                if page_warnings:
                    warnings.extend(page_warnings)

                pages_data.append({
                    "page_num": page_num,
                    "text": text,
                    "is_empty": len(text) == 0,
                    "has_images": has_images,
                    "word_count": words_count,
                    "char_count": chars_count,
                    "warnings": page_warnings
                })

            doc.close()

        except Exception as e:
            warnings.append(f"PDF extraction error: {str(e)}")
            return {
                "success": False,
                "filename": filename,
                "file_type": "pdf",
                "error": str(e),
                "total_pages": 0,
                "pages": [],
                "warnings": warnings,
                "total_words": 0,
                "total_chars": 0
            }

        return {
            "success": True,
            "filename": filename,
            "file_type": "pdf",
            "author": meta_author,
            "title": meta_title,
            "total_pages": len(pages_data),
            "pages": pages_data,
            "warnings": warnings,
            "total_words": total_extracted_words,
            "total_chars": total_extracted_chars
        }

    def extract_docx(self, file_path: str) -> Dict[str, Any]:
        """
        Extracts headings, paragraphs, and tables from a DOCX file using python-docx.
        Preserves structural paragraph/section references.
        """
        filename = os.path.basename(file_path)
        paragraphs_data = []
        warnings = []
        total_extracted_words = 0
        total_extracted_chars = 0

        try:
            doc = docx.Document(file_path)
            props = getattr(doc, "core_properties", None)
            meta_author = (getattr(props, "author", None) or "").strip() or None
            meta_title = (getattr(props, "title", None) or "").strip() or None
            para_index = 0

            # 1. Extract paragraphs and headings
            for p in doc.paragraphs:
                txt = p.text.strip()
                if not txt:
                    continue

                para_index += 1
                is_heading = p.style.name.startswith("Heading") if p.style else False
                heading_level = 1
                if is_heading:
                    try:
                        heading_level = int(p.style.name.replace("Heading", "").strip())
                    except ValueError:
                        heading_level = 2

                w_cnt = len(txt.split())
                c_cnt = len(txt)
                total_extracted_words += w_cnt
                total_extracted_chars += c_cnt

                paragraphs_data.append({
                    "index": para_index,
                    "type": "heading" if is_heading else "paragraph",
                    "level": heading_level if is_heading else None,
                    "text": txt,
                    "word_count": w_cnt,
                    "char_count": c_cnt,
                    "section_ref": f"Paragraph {para_index}"
                })

            # 2. Extract tables
            table_idx = 0
            for table in doc.tables:
                table_idx += 1
                table_rows = []
                for row in table.rows:
                    row_cells = [cell.text.strip() for cell in row.cells]
                    if any(row_cells):
                        table_rows.append(row_cells)

                if table_rows:
                    table_text = "\n".join([" | ".join(row) for row in table_rows])
                    para_index += 1
                    w_cnt = len(table_text.split())
                    c_cnt = len(table_text)
                    total_extracted_words += w_cnt
                    total_extracted_chars += c_cnt

                    paragraphs_data.append({
                        "index": para_index,
                        "type": "table",
                        "level": None,
                        "text": table_text,
                        "table_rows": table_rows,
                        "word_count": w_cnt,
                        "char_count": c_cnt,
                        "section_ref": f"Table {table_idx}"
                    })

            if not paragraphs_data:
                warnings.append("DOCX document contains no readable paragraphs or tables.")

        except Exception as e:
            warnings.append(f"DOCX extraction error: {str(e)}")
            return {
                "success": False,
                "filename": filename,
                "file_type": "docx",
                "error": str(e),
                "total_paragraphs": 0,
                "paragraphs": [],
                "warnings": warnings,
                "total_words": 0,
                "total_chars": 0
            }

        return {
            "success": True,
            "filename": filename,
            "file_type": "docx",
            "author": meta_author,
            "title": meta_title,
            "total_paragraphs": len(paragraphs_data),
            "paragraphs": paragraphs_data,
            "warnings": warnings,
            "total_words": total_extracted_words,
            "total_chars": total_extracted_chars
        }

    def extract_document(self, file_path: str) -> Dict[str, Any]:
        """Auto-detects file extension and routes to appropriate extractor."""
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            return self.extract_pdf(file_path)
        elif ext == ".docx":
            return self.extract_docx(file_path)
        else:
            return {
                "success": False,
                "filename": os.path.basename(file_path),
                "error": "File format not supported. Please upload a PDF or DOCX file.",
                "warnings": ["File format not supported. Please upload a PDF or DOCX file."]
            }
