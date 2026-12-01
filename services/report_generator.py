"""
Report Generator for TextLens.
Exports structured Markdown and PDF summary reports with executive metrics,
passage breakdown, and limitations disclaimer.
"""

import os
from datetime import datetime
from typing import Dict, Any
import pymupdf


class ReportGenerator:
    @staticmethod
    def generate_markdown_report(analysis_result: Dict[str, Any]) -> str:
        """Generates a clean, comprehensive Markdown report."""
        meta = analysis_result.get("metadata", {})
        doc_name = meta.get("filename", "Direct Input Text")
        date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        model_version = meta.get("model_version", "TextLens Ensemble (V3)")

        lines = [
            f"# TextLens Analysis Report",
            f"\n**Document / Input:** {doc_name}",
            f"**Analysis Date:** {date_str}",
            f"**Model Engine:** {model_version}\n",
            "---",
            "\n## Executive Summary\n",
            f"- **Overall Assessment:** **{analysis_result.get('overall_prediction')}** ({analysis_result.get('confidence')}%)",
            f"- **Estimated AI-Written:** {analysis_result.get('ai_percentage')}%",
            f"- **Estimated Human-Written:** {analysis_result.get('human_percentage')}%",
            f"- **Uncertain Content:** {analysis_result.get('uncertain_percentage')}%",
            f"- **Total Words Analyzed:** {analysis_result.get('total_words'):,}",
            f"- **Total Characters:** {analysis_result.get('total_chars'):,}",
            f"- **Analyzed Passages:** {analysis_result.get('total_passages'):,}\n",
            "### Methodology & Aggregation",
            f"{analysis_result.get('methodology')}\n",
            "---",
            "\n## Detailed Passage Breakdown\n"
        ]

        # AI Passages
        ai_passages = analysis_result.get("ai_passages", [])
        lines.append(f"### 1. AI-Written Passages ({len(ai_passages)} found)\n")
        if not ai_passages:
            lines.append("*No passages met the high-confidence AI-written threshold.*\n")
        else:
            for p in ai_passages:
                lines.append(f"#### Passage {p.get('chunk_id')} — {p.get('source_ref', 'Section')}")
                lines.append(f"- **AI Probability:** {p.get('ai_probability', 0.0)*100:.1f}% | **Words:** {p.get('word_count')}")
                lines.append(f"> {p.get('text')}\n")

        # Human Passages
        human_passages = analysis_result.get("human_passages", [])
        lines.append(f"### 2. Human-Written Passages ({len(human_passages)} found)\n")
        if not human_passages:
            lines.append("*No passages met the high-confidence human-written threshold.*\n")
        else:
            for p in human_passages:
                lines.append(f"#### Passage {p.get('chunk_id')} — {p.get('source_ref', 'Section')}")
                lines.append(f"- **Human Probability:** {p.get('human_probability', 0.0)*100:.1f}% | **Words:** {p.get('word_count')}")
                lines.append(f"> {p.get('text')}\n")

        # Uncertain Passages
        uncertain_passages = analysis_result.get("uncertain_passages", [])
        lines.append(f"### 3. Uncertain Passages ({len(uncertain_passages)} found)\n")
        if not uncertain_passages:
            lines.append("*No passages exhibited borderline or uncertain linguistic patterns.*\n")
        else:
            for p in uncertain_passages:
                lines.append(f"#### Passage {p.get('chunk_id')} — {p.get('source_ref', 'Section')}")
                lines.append(f"- **AI Probability:** {p.get('ai_probability', 0.0)*100:.1f}% | **Human Probability:** {p.get('human_probability', 0.0)*100:.1f}% | **Words:** {p.get('word_count')}")
                lines.append(f"> {p.get('text')}\n")

        lines.extend([
            "---",
            "\n## Important Limitations & Ethical Disclosure\n",
            "> [!IMPORTANT]",
            f"> {analysis_result.get('disclaimer')}",
            "> Detection scores should always be used as an informative aid rather than conclusive evidence of academic or professional misconduct."
        ])

        return "\n".join(lines)

    @staticmethod
    def generate_pdf_report(analysis_result: Dict[str, Any], output_path: str) -> str:
        """
        Generates a professional PDF report using PyMuPDF.
        """
        meta = analysis_result.get("metadata", {})
        doc_name = meta.get("filename", "Direct Input Text")
        date_str = datetime.now().strftime("%Y-%m-%d %H:%M")
        model_ver = meta.get("model_version", "TextLens Ensemble (V3)")

        doc = pymupdf.open()
        
        # Page 1: Executive Summary & Overview
        page = doc.new_page(width=595, height=842) # A4
        margin = 45
        y = 50

        # Header Title
        page.insert_text((margin, y), "TextLens — Analysis Report", fontsize=20, fontname="helv", color=(0.25, 0.16, 0.55))
        y += 24
        page.insert_text((margin, y), f"Generated: {date_str}  |  Model: {model_ver}", fontsize=9, fontname="helv", color=(0.4, 0.45, 0.5))
        y += 20
        page.draw_line((margin, y), (550, y), color=(0.8, 0.85, 0.9), width=1.5)
        y += 25

        # Document Details Card
        page.draw_rect(pymupdf.Rect(margin, y, 550, y + 45), color=(0.92, 0.95, 0.98), fill=(0.96, 0.98, 1.0))
        page.insert_text((margin + 12, y + 18), f"Target: {doc_name[:65]}", fontsize=11, fontname="helv", color=(0.1, 0.15, 0.25))
        page.insert_text((margin + 12, y + 34), f"Analyzed: {analysis_result.get('total_words', 0):,} words  |  {analysis_result.get('total_chars', 0):,} characters  |  {analysis_result.get('total_passages', 0)} passages", fontsize=9, fontname="helv", color=(0.3, 0.35, 0.45))
        y += 65

        # Key Metrics Boxes
        pred = analysis_result.get("overall_prediction", "UNCERTAIN")
        box_width = 115
        gap = 14
        
        # 1. Prediction Box
        r1 = pymupdf.Rect(margin, y, margin + box_width, y + 60)
        p_col = (0.85, 0.2, 0.2) if pred == "AI-WRITTEN" else ((0.15, 0.65, 0.3) if pred == "HUMAN-WRITTEN" else (0.85, 0.55, 0.1))
        page.draw_rect(r1, color=p_col, fill=(0.98, 0.98, 0.98), width=1.2)
        page.insert_text((margin + 8, y + 20), "PREDICTION", fontsize=8, fontname="helv", color=(0.4, 0.4, 0.4))
        page.insert_text((margin + 8, y + 42), pred, fontsize=11, fontname="helv", color=p_col)

        # 2. AI Pct Box
        r2 = pymupdf.Rect(margin + box_width + gap, y, margin + 2*box_width + gap, y + 60)
        page.draw_rect(r2, color=(0.85, 0.85, 0.88), fill=(0.98, 0.98, 0.98))
        page.insert_text((margin + box_width + gap + 8, y + 20), "AI ESTIMATE", fontsize=8, fontname="helv", color=(0.4, 0.4, 0.4))
        page.insert_text((margin + box_width + gap + 8, y + 45), f"{analysis_result.get('ai_percentage', 0)}%", fontsize=14, fontname="helv", color=(0.85, 0.2, 0.2))

        # 3. Human Pct Box
        r3 = pymupdf.Rect(margin + 2*(box_width + gap), y, margin + 3*box_width + 2*gap, y + 60)
        page.draw_rect(r3, color=(0.85, 0.85, 0.88), fill=(0.98, 0.98, 0.98))
        page.insert_text((margin + 2*(box_width + gap) + 8, y + 20), "HUMAN ESTIMATE", fontsize=8, fontname="helv", color=(0.4, 0.4, 0.4))
        page.insert_text((margin + 2*(box_width + gap) + 8, y + 45), f"{analysis_result.get('human_percentage', 0)}%", fontsize=14, fontname="helv", color=(0.15, 0.65, 0.3))

        # 4. Uncertain Box
        r4 = pymupdf.Rect(margin + 3*(box_width + gap), y, 550, y + 60)
        page.draw_rect(r4, color=(0.85, 0.85, 0.88), fill=(0.98, 0.98, 0.98))
        page.insert_text((margin + 3*(box_width + gap) + 8, y + 20), "UNCERTAIN", fontsize=8, fontname="helv", color=(0.4, 0.4, 0.4))
        page.insert_text((margin + 3*(box_width + gap) + 8, y + 45), f"{analysis_result.get('uncertain_percentage', 0)}%", fontsize=14, fontname="helv", color=(0.85, 0.55, 0.1))

        y += 85

        # Methodology text
        page.insert_text((margin, y), "Aggregation Methodology", fontsize=12, fontname="helv", color=(0.1, 0.2, 0.35))
        y += 18
        # Wrap methodology text at word boundaries using PyMuPDF font measurement
        meth_words = (analysis_result.get("methodology", "") or "").split()
        cur_line = []
        for w in meth_words:
            cand = " ".join(cur_line + [w])
            if pymupdf.get_text_length(cand, fontname="helv", fontsize=9) > (550 - margin) and cur_line:
                page.insert_text((margin, y), " ".join(cur_line), fontsize=9, fontname="helv", color=(0.3, 0.3, 0.35))
                y += 13
                cur_line = [w]
            else:
                cur_line.append(w)
        if cur_line:
            page.insert_text((margin, y), " ".join(cur_line), fontsize=9, fontname="helv", color=(0.3, 0.3, 0.35))
            y += 13

        y += 15

        # Passages Header
        page.insert_text((margin, y), "Passage Analysis Summary", fontsize=12, fontname="helv", color=(0.1, 0.2, 0.35))
        y += 20

        all_p = analysis_result.get("all_passages", [])
        for idx, p in enumerate(all_p[:15]): # Include top passages on PDF
            if y > 760:
                # Add new page
                page = doc.new_page(width=595, height=842)
                y = 50
                page.insert_text((margin, y), "Passage Analysis (Continued)", fontsize=14, fontname="helv", color=(0.1, 0.2, 0.35))
                y += 25

            cat = p.get("classification", "UNCERTAIN")
            c_color = (0.85, 0.2, 0.2) if cat == "AI-WRITTEN" else ((0.15, 0.65, 0.3) if cat == "HUMAN-WRITTEN" else (0.85, 0.55, 0.1))
            
            ref_txt = f"[{cat}] Passage {p.get('chunk_id')} ({p.get('source_ref')}) — {p.get('word_count')} words | Conf: {p.get('confidence', 0)}%"
            page.insert_text((margin, y), ref_txt, fontsize=9, fontname="helv", color=c_color)
            y += 13

            snippet = p.get("text", "")[:160].replace("\n", " ") + ("..." if len(p.get("text", "")) > 160 else "")
            page.insert_text((margin + 10, y), f'"{snippet}"', fontsize=8, fontname="helv", color=(0.25, 0.25, 0.3))
            y += 20

        # Disclaimer at end
        if y > 730:
            page = doc.new_page(width=595, height=842)
            y = 50
        else:
            y += 15

        page.draw_line((margin, y), (550, y), color=(0.85, 0.85, 0.85), width=1)
        y += 18
        page.insert_text((margin, y), "Limitations & Probabilistic Notice:", fontsize=9, fontname="helv", color=(0.4, 0.4, 0.4))
        y += 14
        disc_text = analysis_result.get("disclaimer", "")
        for line in [disc_text[i:i+90] for i in range(0, len(disc_text), 90)]:
            page.insert_text((margin, y), line, fontsize=8, fontname="helv", color=(0.5, 0.5, 0.5))
            y += 12

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        doc.save(output_path)
        doc.close()
        return output_path
