"""
Markdown Converter for TextLens AI Text Detector.
Converts extracted PDF and DOCX structural contents into clean,
standardized Markdown with proper headings, page boundaries, and tables.
"""

from typing import Dict, Any


class MarkdownConverter:
    @staticmethod
    def to_markdown(extraction_result: Dict[str, Any]) -> str:
        """
        Converts extraction result dictionary (from DocumentExtractor)
        into a well-structured Markdown string.
        """
        if not extraction_result or not extraction_result.get("success"):
            return f"# Document Extraction Error\n\n{extraction_result.get('error', 'Unable to extract document.')}"

        file_type = extraction_result.get("file_type", "")
        filename = extraction_result.get("filename", "Document")
        doc_title = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()

        md_lines = [f"# {doc_title}\n"]

        # If warnings exist, include diagnostic banner
        warnings = extraction_result.get("warnings", [])
        if warnings:
            md_lines.append("> [!NOTE] Extraction Warnings")
            for w in warnings:
                md_lines.append(f"> - {w}")
            md_lines.append("\n")

        if file_type == "pdf":
            pages = extraction_result.get("pages", [])
            for page in pages:
                page_num = page.get("page_num", 1)
                text = page.get("text", "")
                md_lines.append(f"## Page {page_num}\n")
                if text:
                    md_lines.append(text)
                else:
                    if page.get("has_images"):
                        md_lines.append("*[Image-only page — no extractable text]*")
                    else:
                        md_lines.append("*[Empty page]*")
                md_lines.append("\n")

        elif file_type == "docx":
            paragraphs = extraction_result.get("paragraphs", [])
            current_section = 1
            for p in paragraphs:
                p_type = p.get("type", "paragraph")
                text = p.get("text", "")

                if p_type == "heading":
                    lvl = p.get("level", 2)
                    hashes = "#" * max(2, min(lvl + 1, 6))
                    md_lines.append(f"{hashes} {text}\n")
                elif p_type == "table":
                    sec_ref = p.get("section_ref", f"Table {current_section}")
                    md_lines.append(f"### {sec_ref}\n")
                    table_rows = p.get("table_rows", [])
                    if table_rows:
                        # Create markdown table
                        header = table_rows[0]
                        md_lines.append("| " + " | ".join(header) + " |")
                        md_lines.append("| " + " | ".join(["---"] * len(header)) + " |")
                        for r in table_rows[1:]:
                            # Pad row to header length if needed
                            padded = r + [""] * (len(header) - len(r))
                            md_lines.append("| " + " | ".join(padded[:len(header)]) + " |")
                    else:
                        md_lines.append(text)
                    md_lines.append("\n")
                else:
                    md_lines.append(f"{text}\n")
                current_section += 1

        return "\n".join(md_lines)
