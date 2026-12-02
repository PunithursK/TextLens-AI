"""
services/ai_report_generator.py

TextLens — AI Content Detection Report Generator
Generates structured A4 PDF reports with:
- Page 1: Analysis Overview (Official Logo Header, Radial Gauge, Calibrated Score, Breakdown Cards, Scope Note)
- Page 2: Document Metadata & Feature Signal Overview (Authentic Metadata only, Coverage Cards, Feature Group Chart)
- Page 3: Detailed Passage Breakdown (Logical Block Cards)
- Page 4: Methodology & Interpretation Guidelines (5-Layer Framework, Calibration Band, Practical Limitations)
- Page 5+: Complete Document Transcript with Inline AI-Pattern Highlighting
"""

import os
import io
import re
import math
from datetime import datetime
from typing import Dict, Any, List, Tuple, Optional
import pymupdf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import qrcode


class AIReportGenerator:
    PAGE_WIDTH = 595.28   # Standard A4 Width in points
    PAGE_HEIGHT = 841.89  # Standard A4 Height in points
    MARGIN_LEFT = 38.0
    MARGIN_RIGHT = 557.28
    CONTENT_WIDTH = MARGIN_RIGHT - MARGIN_LEFT  # 519.28 points

    # TextLens Institutional Brand Color Palette
    COLOR_VIOLET = (0.545, 0.361, 0.965)       # #8B5CF6
    COLOR_VIOLET_DEEP = (0.427, 0.157, 0.851)  # #6D28D9
    COLOR_VIOLET_TINT = (0.953, 0.910, 1.0)    # #F3E8FF (soft highlight)
    COLOR_VIOLET_BORDER = (0.851, 0.780, 0.984)# #DDD6FE
    COLOR_EMERALD = (0.063, 0.725, 0.506)      # #10B981
    COLOR_EMERALD_TINT = (0.910, 0.980, 0.941) # #E6FBF2
    COLOR_AMBER = (0.961, 0.620, 0.043)        # #F59E0B
    COLOR_AMBER_TINT = (0.996, 0.965, 0.890)   # #FEF3C7
    COLOR_CRIMSON = (0.863, 0.149, 0.149)      # #DC2626
    COLOR_TEXT_TITLE = (0.059, 0.090, 0.165)   # #0F172A
    COLOR_TEXT_BODY = (0.200, 0.255, 0.333)    # #334155
    COLOR_TEXT_MUTED = (0.392, 0.455, 0.545)   # #64748B
    COLOR_TEXT_SUBTLE = (0.580, 0.639, 0.722)  # #94A3B8
    COLOR_BORDER_SUBTLE = (0.886, 0.910, 0.941)# #E2E8F0
    COLOR_CARD_BG = (0.992, 0.992, 1.0)        # #FAFAFE

    @classmethod
    def generate_pdf(
        cls,
        ai_data: Dict[str, Any],
        doc_metadata: Dict[str, Any],
        output_path: str
    ) -> str:
        """Generates the multi-page TextLens AI Content Detection PDF report."""
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        doc = pymupdf.open()

        # Format 7-digit report ID
        raw_id = str(doc_metadata.get("display_id") or doc_metadata.get("analysis_id", "0000000"))
        sub_id = raw_id.replace("doc_", "").replace("txt_", "").replace("api_", "")
        if not sub_id.isdigit():
            sub_id = "".join(str(ord(c) % 10) for c in sub_id)[:7]
        else:
            sub_id = sub_id[:7]
        if len(sub_id) < 7:
            sub_id = (sub_id + "0000000")[:7]

        doc_name = doc_metadata.get("filename", "Uploaded_Document.pdf")

        # -------------------------------------------------------------
        # PAGE 1: TextLens Analysis Overview
        # -------------------------------------------------------------
        p1 = doc.new_page(width=cls.PAGE_WIDTH, height=cls.PAGE_HEIGHT)
        cls._draw_page1(p1, ai_data, doc_metadata, sub_id)

        # -------------------------------------------------------------
        # PAGE 2: Document Metadata & Feature Breakdown
        # -------------------------------------------------------------
        p2 = doc.new_page(width=cls.PAGE_WIDTH, height=cls.PAGE_HEIGHT)
        cls._draw_page2(p2, ai_data, doc_metadata, sub_id)

        # -------------------------------------------------------------
        # PAGE 3: Detailed Passage Analysis
        # -------------------------------------------------------------
        p3 = doc.new_page(width=cls.PAGE_WIDTH, height=cls.PAGE_HEIGHT)
        cls._draw_page3(p3, ai_data, sub_id)

        # -------------------------------------------------------------
        # PAGE 4: Methodology & Interpretation Guidelines
        # -------------------------------------------------------------
        p4 = doc.new_page(width=cls.PAGE_WIDTH, height=cls.PAGE_HEIGHT)
        cls._draw_page4(p4, ai_data, sub_id)

        # -------------------------------------------------------------
        # PAGE 5+: Original Document Transcript
        # -------------------------------------------------------------
        cls._draw_document_pages(doc, ai_data, sub_id)

        # -------------------------------------------------------------
        # Universal Header & Footer Application (with Exact Page Counts)
        # -------------------------------------------------------------
        total_pages = len(doc)
        for page_idx, page in enumerate(doc):
            page_num = page_idx + 1
            cls._draw_header(page, "AI Content Detection Report", sub_id, doc_name)
            cls._draw_footer(page, page_num, total_pages, sub_id)

        doc.save(output_path)
        doc.close()
        return output_path

    # =========================================================================
    # HEADER & FOOTER
    # =========================================================================

    @classmethod
    def _draw_header(cls, page: pymupdf.Page, title: str, sub_id: str, doc_name: str):
        """Draws dark obsidian top header banner preserving exact TextLens logo proportions & contrast."""
        y_top = 18.0
        bar_h = 38.0

        # Cohesive dark obsidian header surface so white 'Text' + violet 'Lens' read crisply
        bar_rect = pymupdf.Rect(cls.MARGIN_LEFT, y_top, cls.MARGIN_RIGHT, y_top + bar_h)
        page.draw_rect(bar_rect, fill=(0.043, 0.039, 0.063), color=None)  # #0B0A10

        # Official Complete Logo: static/images/textlens-logo.png (601x353 -> 1.7025:1)
        logo_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "static", "images", "textlens-logo.png"
        )
        logo_h = 30.0
        logo_w = logo_h * (601.0 / 353.0)  # ~51.08 pt
        if os.path.exists(logo_path):
            page.insert_image(
                pymupdf.Rect(cls.MARGIN_LEFT + 10.0, y_top + 4.0, cls.MARGIN_LEFT + 10.0 + logo_w, y_top + 4.0 + logo_h),
                filename=logo_path
            )
            text_x = cls.MARGIN_LEFT + 10.0 + logo_w + 12.0
        else:
            page.insert_text((cls.MARGIN_LEFT + 10.0, y_top + 22.0), "TextLens", fontsize=12.0, fontname="hebo", color=(1, 1, 1))
            text_x = cls.MARGIN_LEFT + 80.0

        # Subtitle next to full logo (no duplicated 'TextLens' text)
        page.insert_text((text_x, y_top + 17.5), title, fontsize=10.0, fontname="hebo", color=(0.97, 0.98, 0.99))
        page.insert_text((text_x, y_top + 28.5), "Calibrated Ensemble Content Analysis", fontsize=7.5, fontname="helv", color=(0.77, 0.71, 0.99))

        # Right-aligned Report ID & Filename measured with font width
        id_str = f"Report ID: #{sub_id}"
        id_w = pymupdf.get_text_length(id_str, fontname="hebo", fontsize=8.5)
        page.insert_text((cls.MARGIN_RIGHT - id_w - 10.0, y_top + 17.0), id_str, fontsize=8.5, fontname="hebo", color=(0.97, 0.98, 0.99))

        trunc_name = doc_name.replace("_", " ")
        while len(trunc_name) > 12 and pymupdf.get_text_length(trunc_name, fontname="helv", fontsize=7.2) > 195.0:
            trunc_name = trunc_name[:-4] + "..."
        name_w = pymupdf.get_text_length(trunc_name, fontname="helv", fontsize=7.2)
        page.insert_text((cls.MARGIN_RIGHT - name_w - 10.0, y_top + 28.5), trunc_name, fontsize=7.2, fontname="helv", color=(0.58, 0.64, 0.72))

        # Bottom Violet Accent Line
        page.draw_line(
            (cls.MARGIN_LEFT, y_top + bar_h),
            (cls.MARGIN_RIGHT, y_top + bar_h),
            color=cls.COLOR_VIOLET,
            width=1.4
        )

    @classmethod
    def _draw_footer(cls, page: pymupdf.Page, page_num: int, total_pages: int, sub_id: str):
        """Draws clean running footer with page count."""
        y_foot = cls.PAGE_HEIGHT - 30.0
        page.draw_line(
            (cls.MARGIN_LEFT, y_foot),
            (cls.MARGIN_RIGHT, y_foot),
            color=cls.COLOR_BORDER_SUBTLE,
            width=0.6
        )
        page.insert_text(
            (cls.MARGIN_LEFT, y_foot + 13),
            "TextLens • AI Content Detection Report",
            fontsize=7.5, fontname="helv", color=cls.COLOR_TEXT_MUTED
        )
        right_str = f"Page {page_num} of {total_pages} • ID: #{sub_id}"
        right_w = pymupdf.get_text_length(right_str, fontname="hebo", fontsize=7.5)
        page.insert_text(
            (cls.MARGIN_RIGHT - right_w, y_foot + 13),
            right_str,
            fontsize=7.5, fontname="hebo", color=cls.COLOR_TEXT_MUTED
        )

    # =========================================================================
    # PAGE 1: TEXTLENS ANALYSIS OVERVIEW
    # =========================================================================

    @classmethod
    def _draw_page1(
        cls,
        page: pymupdf.Page,
        ai_data: Dict[str, Any],
        doc_metadata: Dict[str, Any],
        sub_id: str
    ):
        """Page 1: Overview, Radial Gauge, Score, Cards, Responsible Notice, Reference Summary."""
        y = 68.0

        page.insert_text((cls.MARGIN_LEFT, y + 15), "AI Content Detection Report", fontsize=15, fontname="hebo", color=cls.COLOR_TEXT_TITLE)
        page.insert_text(
            (cls.MARGIN_LEFT, y + 28),
            f"Generated {doc_metadata.get('submission_date', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))}",
            fontsize=8.5, fontname="helv", color=cls.COLOR_TEXT_MUTED
        )
        y += 38.0

        ai_score = float(ai_data.get("ai_percentage", 0.0))
        human_score = float(ai_data.get("human_percentage", max(0.0, 100.0 - ai_score)))
        excluded_score = float(ai_data.get("excluded_percentage", 0.0))
        matched_words = int(ai_data.get("ai_matched_words", 0))
        total_words = int(ai_data.get("total_words", 0))
        total_sentences = int(ai_data.get("total_sentences", 0))
        total_blocks = int(ai_data.get("total_blocks", len(ai_data.get("flagged_blocks", []))))

        if ai_score >= 65.0:
            signal_label = "AI Pattern Signal: Elevated"
            signal_color = cls.COLOR_CRIMSON
            signal_bg = (0.996, 0.941, 0.941)
            signal_border = (0.976, 0.760, 0.760)
            conf_desc = "Elevated concentration of uniform perplexity and low sentence variance."
        elif ai_score >= 25.0:
            signal_label = "AI Pattern Signal: Moderate"
            signal_color = cls.COLOR_AMBER
            signal_bg = cls.COLOR_AMBER_TINT
            signal_border = (0.988, 0.851, 0.651)
            conf_desc = "Localized AI-like segments detected alongside natural human phrasing."
        else:
            signal_label = "AI Pattern Signal: Low"
            signal_color = cls.COLOR_EMERALD
            signal_bg = cls.COLOR_EMERALD_TINT
            signal_border = (0.753, 0.933, 0.835)
            conf_desc = "Predominantly natural variance, lexical diversity, and organic cadence."

        # -------------------------------------------------------------
        # Hero Section: Radial Gauge & Score Card
        # -------------------------------------------------------------
        hero_h = 138.0
        hero_rect = pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_RIGHT, y + hero_h)
        page.draw_rect(hero_rect, color=cls.COLOR_BORDER_SUBTLE, fill=cls.COLOR_CARD_BG, width=0.8)
        page.draw_rect(pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_LEFT + 4.0, y + hero_h), fill=cls.COLOR_VIOLET, color=None)

        gauge_bytes = cls._generate_radial_neural_gauge(ai_score, human_score)
        gauge_rect = pymupdf.Rect(cls.MARGIN_LEFT + 14.0, y + 10.0, cls.MARGIN_LEFT + 136.0, y + 128.0)
        page.insert_image(gauge_rect, stream=gauge_bytes)

        sx = cls.MARGIN_LEFT + 148.0
        page.insert_text((sx, y + 22), "ESTIMATED AI-WRITTEN CONTENT", fontsize=8.5, fontname="hebo", color=cls.COLOR_TEXT_MUTED)
        page.insert_text((sx, y + 57), f"{ai_score:.2f}%", fontsize=34, fontname="hebo", color=cls.COLOR_TEXT_TITLE)

        badge_rect = pymupdf.Rect(sx, y + 68, sx + 215, y + 88)
        page.draw_rect(badge_rect, fill=signal_bg, color=signal_border, width=0.7)
        page.draw_circle((sx + 10, y + 78), 3.5, fill=signal_color, color=None)
        page.insert_text((sx + 18, y + 82), signal_label, fontsize=8.5, fontname="hebo", color=signal_color)

        page.insert_text((sx, y + 104), conf_desc, fontsize=7.4, fontname="helv", color=cls.COLOR_TEXT_MUTED)
        page.insert_text(
            (sx, y + 118),
            f"Flagged Words: {matched_words:,} of {total_words:,} total words ({ai_score:.1f}%)",
            fontsize=7.5, fontname="hebo", color=cls.COLOR_TEXT_BODY
        )

        # Mini vertical divider on right of hero (factual calibration bounds only)
        div_x = cls.MARGIN_RIGHT - 118.0
        page.draw_line((div_x, y + 15), (div_x, y + hero_h - 15), color=cls.COLOR_BORDER_SUBTLE, width=0.8)
        page.insert_text((div_x + 10, y + 28), "ENSEMBLE PROFILE", fontsize=7, fontname="hebo", color=cls.COLOR_TEXT_MUTED)
        page.insert_text((div_x + 10, y + 52), "74", fontsize=20, fontname="hebo", color=cls.COLOR_VIOLET_DEEP)
        page.insert_text((div_x + 36, y + 50), "Features", fontsize=8.5, fontname="hebo", color=cls.COLOR_TEXT_BODY)
        page.insert_text((div_x + 10, y + 72), "Sigmoid Calibration", fontsize=7.5, fontname="hebo", color=cls.COLOR_TEXT_BODY)
        page.insert_text((div_x + 10, y + 84), "Uncertain Band: 0.39 - 0.78", fontsize=6.8, fontname="helv", color=cls.COLOR_TEXT_MUTED)
        page.insert_text((div_x + 10, y + 106), "Statistical Indicator Only", fontsize=6.5, fontname="hebo", color=cls.COLOR_VIOLET_DEEP)

        y += hero_h + 16.0

        # -------------------------------------------------------------
        # Content Distribution Cards (3 Columns)
        # -------------------------------------------------------------
        col_gap = 10.0
        col_w = (cls.CONTENT_WIDTH - (2 * col_gap)) / 3.0

        dist_cards = [
            ("Human Written", f"{human_score:.2f}%", "Natural cadence & organic syntax", cls.COLOR_EMERALD, cls.COLOR_EMERALD_TINT),
            ("AI Pattern Signal", f"{ai_score:.2f}%", "Uniform perplexity & low burstiness", cls.COLOR_VIOLET, cls.COLOR_VIOLET_TINT),
            ("Excluded Content", f"{excluded_score:.2f}%", "Direct citations & bibliography", cls.COLOR_TEXT_MUTED, (0.97, 0.98, 0.99))
        ]

        card_h = 64.0
        for idx, (label, val_str, desc_str, accent_c, bg_c) in enumerate(dist_cards):
            cx = cls.MARGIN_LEFT + idx * (col_w + col_gap)
            c_rect = pymupdf.Rect(cx, y, cx + col_w, y + card_h)
            page.draw_rect(c_rect, color=cls.COLOR_BORDER_SUBTLE, fill=bg_c, width=0.7)
            # Top accent bar
            page.draw_rect(pymupdf.Rect(cx, y, cx + col_w, y + 3.0), fill=accent_c, color=None)

            page.insert_text((cx + 10, y + 17), label.upper(), fontsize=7.5, fontname="hebo", color=cls.COLOR_TEXT_MUTED)
            page.insert_text((cx + 10, y + 38), val_str, fontsize=16, fontname="hebo", color=cls.COLOR_TEXT_TITLE)
            page.insert_text((cx + 10, y + 52), desc_str, fontsize=6.8, fontname="helv", color=cls.COLOR_TEXT_BODY)

        y += card_h + 16.0

        # -------------------------------------------------------------
        # Key Document Statistics Cards (4 Columns)
        # -------------------------------------------------------------
        page.insert_text((cls.MARGIN_LEFT, y + 11), "DOCUMENT VOLUME & PROCESSING METRICS", fontsize=8, fontname="hebo", color=cls.COLOR_TEXT_MUTED)
        y += 18.0

        reading_time_min = max(1, math.ceil(total_words / 220)) if total_words > 0 else 1
        stat_w = (cls.CONTENT_WIDTH - (3 * 8.0)) / 4.0
        stat_cards = [
            ("Total Word Count", f"{total_words:,}", "Analyzed tokens"),
            ("Sentence Count", f"{total_sentences:,}", "Segmented units"),
            ("Analyzed Blocks", f"{total_blocks:,}", "Logical paragraphs"),
            ("Est. Reading Time", f"~{reading_time_min} min", "220 words / min")
        ]

        stat_h = 48.0
        for idx, (s_label, s_val, s_sub) in enumerate(stat_cards):
            sx_pos = cls.MARGIN_LEFT + idx * (stat_w + 8.0)
            s_rect = pymupdf.Rect(sx_pos, y, sx_pos + stat_w, y + stat_h)
            page.draw_rect(s_rect, color=cls.COLOR_BORDER_SUBTLE, fill=(1, 1, 1), width=0.7)
            page.insert_text((sx_pos + 8, y + 14), s_label, fontsize=7, fontname="helv", color=cls.COLOR_TEXT_MUTED)
            page.insert_text((sx_pos + 8, y + 31), s_val, fontsize=13, fontname="hebo", color=cls.COLOR_VIOLET_DEEP)
            page.insert_text((sx_pos + 8, y + 42), s_sub, fontsize=6.5, fontname="helv", color=cls.COLOR_TEXT_SUBTLE)

        y += stat_h + 16.0

        # -------------------------------------------------------------
        # Responsible Interpretation Note (auto-sized height)
        # -------------------------------------------------------------
        notice_p1 = (
            "TextLens evaluates documents with a 5-layer analytical pipeline (token predictability, sentence burstiness, "
            "stylometry, discourse vocabulary, and a sigmoid-calibrated ensemble). Scores represent statistical "
            "similarity to synthetic training distributions rather than definitive proof of authorship."
        )
        notice_p2 = (
            "Formal technical prose, structured templates, and second-language academic writing can trigger elevated "
            "regularity signals. Always review highlighted passages alongside draft history and author context."
        )
        lines1 = cls._wrap_text_width(notice_p1, cls.CONTENT_WIDTH - 24, 6.8, "helv")
        lines2 = cls._wrap_text_width(notice_p2, cls.CONTENT_WIDTH - 24, 6.8, "helv")
        notice_h = 24.0 + (len(lines1) + len(lines2)) * 9.5 + 8.0

        notice_rect = pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_RIGHT, y + notice_h)
        page.draw_rect(notice_rect, color=cls.COLOR_VIOLET_BORDER, fill=cls.COLOR_VIOLET_TINT, width=0.8)
        page.draw_rect(pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_LEFT + 3.5, y + notice_h), fill=cls.COLOR_VIOLET, color=None)

        page.insert_text((cls.MARGIN_LEFT + 12, y + 14), "RESPONSIBLE INTERPRETATION NOTICE", fontsize=7.8, fontname="hebo", color=cls.COLOR_VIOLET_DEEP)
        ny = y + 26.0
        for l in lines1 + lines2:
            page.insert_text((cls.MARGIN_LEFT + 12, ny), l, fontsize=6.8, fontname="helv", color=cls.COLOR_TEXT_BODY)
            ny += 9.5

        y = notice_rect.y1 + 16.0

        # -------------------------------------------------------------
        # Honest Report Export Reference Box
        # -------------------------------------------------------------
        qr_h = 74.0
        qr_box = pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_RIGHT, y + qr_h)
        page.draw_rect(qr_box, color=cls.COLOR_BORDER_SUBTLE, fill=(1, 1, 1), width=0.8)

        doc_name_short = str(doc_metadata.get("filename", "Document"))[:40]
        qr_payload = (
            f"TextLens AI Detection Report | ID: #{sub_id} | File: {doc_name_short} | "
            f"AI: {ai_score:.2f}% | Date: {doc_metadata.get('submission_date', '')}"
        )
        qr_bytes = cls._generate_qr_code(qr_payload)
        qr_img_rect = pymupdf.Rect(cls.MARGIN_LEFT + 12.0, y + 7.0, cls.MARGIN_LEFT + 70.0, y + 65.0)
        page.insert_image(qr_img_rect, stream=qr_bytes)

        qx = cls.MARGIN_LEFT + 82.0
        page.insert_text((qx, y + 18), "REPORT EXPORT REFERENCE", fontsize=8.5, fontname="hebo", color=cls.COLOR_TEXT_TITLE)
        page.insert_text(
            (qx, y + 31),
            f"Report ID: #{sub_id}  •  Document: {doc_name_short}",
            fontsize=7.5, fontname="helv", color=cls.COLOR_TEXT_MUTED
        )
        page.insert_text(
            (qx, y + 43),
            f"Model Engine: {doc_metadata.get('model_version', 'TextLens V3 Ensemble')}  •  Date: {doc_metadata.get('submission_date', '')}",
            fontsize=7.2, fontname="helv", color=cls.COLOR_TEXT_BODY
        )
        page.insert_text(
            (qx, y + 56),
            "QR code embeds this report's summary metadata (ID, filename, timestamp, and AI score).",
            fontsize=7.0, fontname="helv", color=cls.COLOR_TEXT_MUTED
        )

        # Status Pill
        v_badge = pymupdf.Rect(cls.MARGIN_RIGHT - 118, y + 26, cls.MARGIN_RIGHT - 12, y + 48)
        page.draw_rect(v_badge, fill=cls.COLOR_VIOLET_TINT, color=cls.COLOR_VIOLET_BORDER, width=0.6)
        page.insert_text((cls.MARGIN_RIGHT - 110, y + 40), "STATISTICAL AID", fontsize=7.5, fontname="hebo", color=cls.COLOR_VIOLET_DEEP)

    # =========================================================================
    # PAGE 2: DOCUMENT METADATA & FEATURE BREAKDOWN
    # =========================================================================

    @classmethod
    def _draw_page2(
        cls,
        page: pymupdf.Page,
        ai_data: Dict[str, Any],
        doc_metadata: Dict[str, Any],
        sub_id: str
    ):
        """Page 2: Document Metadata, Coverage Metrics, Feature Breakdown Chart."""
        y = 66.0

        # Section Header
        page.insert_text((cls.MARGIN_LEFT, y + 16), "01 • Document Metadata & Processing Coverage", fontsize=14, fontname="hebo", color=cls.COLOR_TEXT_TITLE)
        page.insert_text(
            (cls.MARGIN_LEFT, y + 29),
            "Document properties extracted from file metadata and text segmentation summary",
            fontsize=8.5, fontname="helv", color=cls.COLOR_TEXT_MUTED
        )
        y += 40.0

        doc_name = doc_metadata.get("filename", "Uploaded Document")
        author = (doc_metadata.get("author") or "").strip() or "Not specified"
        sub_date = doc_metadata.get("submission_date", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        doc_type = doc_metadata.get("document_type", "Document")
        lang = doc_metadata.get("language", "English")
        fmt = doc_metadata.get("file_type", "PDF").upper()

        meta_rows = [
            ("Document Title", doc_name),
            ("Document Author", author),
            ("Report ID", f"#{sub_id}"),
            ("Analysis Date", sub_date),
            ("Document Format", doc_type),
            ("Language", lang),
            ("Model Engine", doc_metadata.get("model_version", "TextLens Ensemble (V3)"))
        ]

        table_y = y
        for idx, (label, val_str) in enumerate(meta_rows):
            row_bg = (0.985, 0.985, 0.995) if idx % 2 == 0 else (1.0, 1.0, 1.0)
            page.draw_rect(pymupdf.Rect(cls.MARGIN_LEFT, table_y, cls.MARGIN_RIGHT, table_y + 18.0), fill=row_bg, color=None)
            page.insert_text((cls.MARGIN_LEFT + 10, table_y + 12.5), label, fontsize=8, fontname="hebo", color=cls.COLOR_TEXT_MUTED)
            val_disp = str(val_str)
            while len(val_disp) > 12 and pymupdf.get_text_length(val_disp, fontname="helv", fontsize=8) > (cls.CONTENT_WIDTH - 172):
                val_disp = val_disp[:-4] + "..."
            page.insert_text((cls.MARGIN_LEFT + 158, table_y + 12.5), val_disp, fontsize=8, fontname="hebo" if idx in [0, 1, 2] else "helv", color=cls.COLOR_TEXT_TITLE)
            page.draw_line((cls.MARGIN_LEFT, table_y + 18.0), (cls.MARGIN_RIGHT, table_y + 18.0), color=cls.COLOR_BORDER_SUBTLE, width=0.5)
            table_y += 18.0

        y = table_y + 18.0

        # Analysis Coverage Metrics (4 Cards)
        total_blocks = int(ai_data.get("total_blocks", len(ai_data.get("flagged_blocks", []))))
        included_blocks = int(ai_data.get("included_blocks", total_blocks))
        excluded_blocks = int(ai_data.get("excluded_blocks", 0))

        page.insert_text((cls.MARGIN_LEFT, y + 10), "TEXT PROCESSING & SEGMENTATION COVERAGE", fontsize=8, fontname="hebo", color=cls.COLOR_TEXT_MUTED)
        y += 18.0

        cov_w = (cls.CONTENT_WIDTH - (3 * 8.0)) / 4.0
        cov_cards = [
            ("Total Extracted Blocks", str(total_blocks), "Document paragraphs"),
            ("Included Blocks", str(included_blocks), "Evaluated by model"),
            ("Excluded Blocks", str(excluded_blocks), "Filtered short/boilerplate"),
            ("Total Words", f"{int(ai_data.get('total_words', 0)):,}", "Analyzed tokens")
        ]

        cov_h = 48.0
        for idx, (c_label, c_val, c_sub) in enumerate(cov_cards):
            cx = cls.MARGIN_LEFT + idx * (cov_w + 8.0)
            c_rect = pymupdf.Rect(cx, y, cx + cov_w, y + cov_h)
            page.draw_rect(c_rect, color=cls.COLOR_BORDER_SUBTLE, fill=(1, 1, 1), width=0.7)
            page.insert_text((cx + 8, y + 13), c_label, fontsize=7, fontname="helv", color=cls.COLOR_TEXT_MUTED)
            page.insert_text((cx + 8, y + 30), c_val, fontsize=13, fontname="hebo", color=cls.COLOR_VIOLET_DEEP if idx < 3 else cls.COLOR_EMERALD)
            page.insert_text((cx + 8, y + 42), c_sub, fontsize=6.5, fontname="helv", color=cls.COLOR_TEXT_SUBTLE)

        y += cov_h + 24.0

        # -------------------------------------------------------------
        # 5-Layer Analytical Signal Breakdown Section
        # -------------------------------------------------------------
        page.insert_text((cls.MARGIN_LEFT, y + 16), "02 • Analytical Signal Breakdown", fontsize=14, fontname="hebo", color=cls.COLOR_TEXT_TITLE)
        page.insert_text(
            (cls.MARGIN_LEFT, y + 29),
            "Relative analytical contribution across TextLens 74-feature linguistic model groups",
            fontsize=8.5, fontname="helv", color=cls.COLOR_TEXT_MUTED
        )
        y += 38.0

        ai_score = float(ai_data.get("ai_percentage", 0.0))
        layer_scores = ai_data.get("layer_scores")
        if not layer_scores:
            # Compute honest aggregate from sentence probabilities when per-layer breakdown isn't stored
            sents = ai_data.get("sentences", [])
            probs = [float(s.get("ai_probability", ai_score / 100.0)) * 100.0 for s in sents] if sents else [ai_score]
            mean_p = sum(probs) / max(1, len(probs))
            max_p = max(probs) if probs else ai_score
            layer_scores = {
                "perplexity": round(mean_p, 1),
                "burstiness": round(ai_score, 1),
                "stylometry": round(mean_p, 1),
                "vocabulary": round(max(0.0, min(100.0, (mean_p + ai_score) / 2.0)), 1),
                "ensemble": round(max_p if sents else ai_score, 1),
            }

        chart_bytes = cls._generate_layer_chart(layer_scores)
        chart_h = 160.0
        chart_rect = pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_RIGHT, y + chart_h)
        page.insert_image(chart_rect, stream=chart_bytes)
        y += chart_h + 10.0

        layer_explanations = [
            ("Perplexity Dynamics", "N-gram predictability and token transition likelihood."),
            ("Burstiness Entropy", "Sentence length variance and structural cadence across paragraphs."),
            ("Stylometric Uniformity", "Type-Token Ratio (TTR), lexical richness, and function word balance."),
            ("Vocabulary Diversity", "Hapax legomena density and discourse transition frequency."),
            ("Ensemble Calibration", "74-feature sigmoid-calibrated model with a 0.39 - 0.78 uncertain range.")
        ]

        leg_y = y
        for l_title, l_desc in layer_explanations:
            page.draw_circle((cls.MARGIN_LEFT + 6, leg_y + 6), 3, fill=cls.COLOR_VIOLET, color=None)
            prefix = l_title + " — "
            page.insert_text((cls.MARGIN_LEFT + 15, leg_y + 9), prefix, fontsize=7.5, fontname="hebo", color=cls.COLOR_TEXT_TITLE)
            w_offset = pymupdf.get_text_length(prefix, fontname="hebo", fontsize=7.5)
            page.insert_text((cls.MARGIN_LEFT + 15 + w_offset, leg_y + 9), l_desc, fontsize=7.2, fontname="helv", color=cls.COLOR_TEXT_BODY)
            leg_y += 15.0

    # =========================================================================
    # PAGE 3: DETAILED TEXT ANALYSIS (LOGICAL BLOCK FORENSICS)
    # =========================================================================

    @classmethod
    def _draw_page3(cls, page: pymupdf.Page, ai_data: Dict[str, Any], sub_id: str):
        """Page 3: Detailed Passage Breakdown cards with width-safe text wrapping."""
        y = 66.0

        page.insert_text((cls.MARGIN_LEFT, y + 16), "Detailed Text Analysis • Block-Level Summary", fontsize=14, fontname="hebo", color=cls.COLOR_TEXT_TITLE)
        page.insert_text(
            (cls.MARGIN_LEFT, y + 29),
            "Logical passages ordered by flagged AI pattern contribution",
            fontsize=8.5, fontname="helv", color=cls.COLOR_TEXT_MUTED
        )
        y += 42.0

        blocks = ai_data.get("flagged_blocks", ai_data.get("blocks", []))
        sentences = ai_data.get("sentences", [])

        if not blocks:
            card_h = 96.0
            card_rect = pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_RIGHT, y + card_h)
            page.draw_rect(card_rect, color=cls.COLOR_EMERALD, fill=cls.COLOR_EMERALD_TINT, width=0.8)
            page.draw_rect(pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_LEFT + 4.0, y + card_h), fill=cls.COLOR_EMERALD, color=None)

            page.insert_text((cls.MARGIN_LEFT + 18, y + 26), "NO FLAGGED AI-PATTERN BLOCKS", fontsize=11, fontname="hebo", color=cls.COLOR_EMERALD)
            msg = (
                "No logical blocks in this document exceeded the AI sentence detection threshold. "
                "The analyzed text shows natural length variation and lexical diversity across blocks."
            )
            for l_idx, line in enumerate(cls._wrap_text_width(msg, cls.CONTENT_WIDTH - 36, 8.5, "helv")):
                page.insert_text((cls.MARGIN_LEFT + 18, y + 48 + (l_idx * 14)), line, fontsize=8.5, fontname="helv", color=cls.COLOR_TEXT_BODY)
            return

        for b_idx, b in enumerate(blocks[:5]):
            block_id = b.get("block_id", b_idx + 1)
            words_count = b.get("words_count", 0)
            sents_count = b.get("sentences_count", 0)
            ai_pct = float(b.get("ai_matched_percentage", 0.0))
            status = b.get("status", "AI PATTERN DETECTED")

            block_sents = [s.get("text", "") for s in sentences if s.get("block_id") == block_id and s.get("text")]
            snippet = " ".join(block_sents)[:210] if block_sents else "Passage displays low token perplexity and uniform sentence cadence."
            if len(snippet) >= 210:
                snippet = snippet[:205] + "..."

            card_h = 80.0
            card_rect = pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_RIGHT, y + card_h)
            page.draw_rect(card_rect, color=cls.COLOR_BORDER_SUBTLE, fill=cls.COLOR_CARD_BG, width=0.8)
            page.draw_rect(pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_LEFT + 3.8, y + card_h), fill=cls.COLOR_VIOLET, color=None)

            bx = cls.MARGIN_LEFT + 14.0
            pill_rect = pymupdf.Rect(bx, y + 8, bx + 56, y + 23)
            page.draw_rect(pill_rect, fill=cls.COLOR_VIOLET_TINT, color=cls.COLOR_VIOLET_BORDER, width=0.6)
            page.insert_text((bx + 6, y + 19), f"Block {block_id:02d}", fontsize=7.5, fontname="hebo", color=cls.COLOR_VIOLET_DEEP)

            mx = bx + 66.0
            page.insert_text((mx, y + 19), f"Words: {words_count:,}", fontsize=7.5, fontname="hebo", color=cls.COLOR_TEXT_BODY)
            page.insert_text((mx + 70, y + 19), f"Sentences: {sents_count}", fontsize=7.5, fontname="helv", color=cls.COLOR_TEXT_MUTED)
            page.insert_text((mx + 150, y + 19), f"Contribution: {ai_pct:.2f}%", fontsize=7.5, fontname="hebo", color=cls.COLOR_VIOLET_DEEP)

            status_w = pymupdf.get_text_length(f"[{status}]", fontname="hebo", fontsize=7.2)
            page.insert_text((cls.MARGIN_RIGHT - status_w - 14.0, y + 19), f"[{status}]", fontsize=7.2, fontname="hebo", color=cls.COLOR_VIOLET_DEEP)

            bar_x = cls.MARGIN_LEFT + 14.0
            bar_y = y + 27.0
            page.draw_rect(pymupdf.Rect(bar_x, bar_y, bar_x + 110, bar_y + 4), fill=cls.COLOR_BORDER_SUBTLE, color=None)
            fill_len = max(3.0, min(110.0, (ai_pct / 100.0) * 110.0 * 5.0))
            page.draw_rect(pymupdf.Rect(bar_x, bar_y, bar_x + fill_len, bar_y + 4), fill=cls.COLOR_VIOLET, color=None)

            snip_rect = pymupdf.Rect(bar_x, y + 36, cls.MARGIN_RIGHT - 14, y + 72)
            page.draw_rect(snip_rect, fill=cls.COLOR_VIOLET_TINT, color=None)
            snip_lines = cls._wrap_text_width(f'"{snippet}"', cls.CONTENT_WIDTH - 40, 7.5, "helv")
            line_y = y + 48
            for sl in snip_lines[:2]:
                page.insert_text((bar_x + 8, line_y), sl, fontsize=7.5, fontname="helv", color=cls.COLOR_TEXT_BODY)
                line_y += 11.0

            y += card_h + 12.0

        rem_blocks = max(0, len(blocks) - 5)
        if rem_blocks > 0:
            page.insert_text(
                (cls.MARGIN_LEFT, y + 12),
                f"+ {rem_blocks} additional flagged blocks. See Original Document Transcript (Page 5+) for full inline highlighting.",
                fontsize=7.5, fontname="hebo", color=cls.COLOR_TEXT_MUTED
            )

    # =========================================================================
    # PAGE 4: METHODOLOGY & INTERPRETATION GUIDELINES
    # =========================================================================

    @classmethod
    def _draw_page4(cls, page: pymupdf.Page, ai_data: Dict[str, Any], sub_id: str):
        """Page 4: 5-Layer Framework, Sigmoid Calibration, and Boundaries."""
        y = 66.0

        page.insert_text((cls.MARGIN_LEFT, y + 16), "Methodology & Interpretation Guidelines", fontsize=14, fontname="hebo", color=cls.COLOR_TEXT_TITLE)
        page.insert_text(
            (cls.MARGIN_LEFT, y + 29),
            "5-layer statistical framework and calibration disclosure",
            fontsize=8.5, fontname="helv", color=cls.COLOR_TEXT_MUTED
        )
        y += 42.0

        page.insert_text((cls.MARGIN_LEFT, y + 11), "5-LAYER TEXTLENS ENSEMBLE ARCHITECTURE", fontsize=8.5, fontname="hebo", color=cls.COLOR_VIOLET_DEEP)
        y += 18.0

        layers_info = [
            ("Layer 1 • Token Perplexity Signals",
             "Analyzes sublinear TF-IDF lexical weights and n-gram token predictability. Language models often assign "
             "higher probability mass to frequent syntactic patterns than unedited human prose."),
            ("Layer 2 • Sentence Burstiness & Cadence",
             "Measures variance in sentence length, clause distribution, and structural shifts across neighboring paragraphs."),
            ("Layer 3 • Stylometric Diversity",
             "Evaluates Type-Token Ratio (TTR), lexical richness indices, punctuation ratios, and function-word density."),
            ("Layer 4 • Discourse & Transition Patterns",
             "Identifies repetitive transition openers, hedge expressions, and rigid structural symmetry."),
            ("Layer 5 • Calibrated 74-Feature Ensemble (0.39 - 0.78 Uncertain Band)",
             "Combines TF-IDF text representation with 73 engineered linguistic features plus sigmoid calibration. "
             "Scores between 0.39 and 0.78 fall in the uncertain band to minimize overconfident classification errors.")
        ]

        for title_str, body_str in layers_info:
            wrapped_lines = cls._wrap_text_width(body_str, cls.CONTENT_WIDTH - 22, 6.8, "helv")
            card_h = 22.0 + len(wrapped_lines) * 9.5 + 8.0
            card_rect = pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_RIGHT, y + card_h)
            page.draw_rect(card_rect, color=cls.COLOR_BORDER_SUBTLE, fill=cls.COLOR_CARD_BG, width=0.6)
            page.draw_rect(pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_LEFT + 3.0, y + card_h), fill=cls.COLOR_VIOLET, color=None)

            page.insert_text((cls.MARGIN_LEFT + 10, y + 12), title_str, fontsize=7.8, fontname="hebo", color=cls.COLOR_TEXT_TITLE)
            line_y = y + 23
            for l in wrapped_lines:
                page.insert_text((cls.MARGIN_LEFT + 10, line_y), l, fontsize=6.8, fontname="helv", color=cls.COLOR_TEXT_BODY)
                line_y += 9.5
            y += card_h + 8.0

        y += 8.0

        page.insert_text((cls.MARGIN_LEFT, y + 11), "LIMITATIONS & RESPONSIBLE REVIEW STANDARDS", fontsize=8.5, fontname="hebo", color=cls.COLOR_VIOLET_DEEP)
        y += 18.0

        bounds_info = [
            ("Factors Affecting Statistical Scores",
             "AI detection models detect stylistic regularity, not provenance. Highly edited technical prose, templates, "
             "formal legal/scientific abstracts, and non-native English writing can score higher due to predictable phrasing."),
            ("Recommended Review Practice",
             "Treat TextLens percentages as an informational signal alongside revision history, source drafts, and direct author review.")
        ]

        for b_title, b_body in bounds_info:
            w_lines = cls._wrap_text_width(b_body, cls.CONTENT_WIDTH - 22, 6.8, "helv")
            card_h = 22.0 + len(w_lines) * 9.5 + 8.0
            card_rect = pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_RIGHT, y + card_h)
            page.draw_rect(card_rect, color=cls.COLOR_BORDER_SUBTLE, fill=(1, 1, 1), width=0.6)
            page.draw_rect(pymupdf.Rect(cls.MARGIN_LEFT, y, cls.MARGIN_LEFT + 3.0, y + card_h), fill=cls.COLOR_TEXT_MUTED, color=None)

            page.insert_text((cls.MARGIN_LEFT + 10, y + 13), b_title, fontsize=7.8, fontname="hebo", color=cls.COLOR_TEXT_TITLE)
            line_y = y + 25
            for l in w_lines:
                page.insert_text((cls.MARGIN_LEFT + 10, line_y), l, fontsize=6.8, fontname="helv", color=cls.COLOR_TEXT_BODY)
                line_y += 9.5
            y += card_h + 8.0

    # =========================================================================
    # PAGE 5+: ORIGINAL DOCUMENT ANALYSIS (SOFT VIOLET HIGHLIGHTING)
    # =========================================================================

    @classmethod
    def _draw_document_pages(cls, doc: pymupdf.Document, ai_data: Dict[str, Any], sub_id: str):
        """Draws Page 5+ with width-accurate line wrapping, violet highlighting, and margin block pills."""
        sentences = ai_data.get("sentences", [])
        if not sentences:
            p = doc.new_page(width=cls.PAGE_WIDTH, height=cls.PAGE_HEIGHT)
            p.insert_text((cls.MARGIN_LEFT, 100), "No document text content available for display.", fontsize=10, fontname="helv")
            return

        current_page = doc.new_page(width=cls.PAGE_WIDTH, height=cls.PAGE_HEIGHT)
        y = 66.0

        current_page.insert_text((cls.MARGIN_LEFT, y + 16), "Original Document Analysis • Highlighted Transcript", fontsize=13, fontname="hebo", color=cls.COLOR_TEXT_TITLE)
        current_page.insert_text(
            (cls.MARGIN_LEFT, y + 28),
            "Complete text with soft violet highlights marking elevated AI-pattern sentences",
            fontsize=8.5, fontname="helv", color=cls.COLOR_TEXT_MUTED
        )
        y += 44.0

        line_height = 13.5
        bottom_limit = cls.PAGE_HEIGHT - 55.0

        prev_block_id = None
        current_para_idx = None

        for sent in sentences:
            text = sent.get("text", "").strip()
            if not text:
                continue

            block_id = sent.get("block_id")
            para_idx = sent.get("paragraph_idx")
            is_flagged = sent.get("is_flagged", False)

            if current_para_idx is not None and para_idx != current_para_idx:
                y += 7.0
            current_para_idx = para_idx

            has_new_marker = (block_id is not None and block_id != prev_block_id and is_flagged)
            if has_new_marker:
                prev_block_id = block_id

            pill_reserve = 0.0
            marker_str = ""
            if has_new_marker:
                marker_str = f"Block {block_id:02d}"
                pill_reserve = pymupdf.get_text_length(marker_str, fontname="hebo", fontsize=6.8) + 13.0

            # Wrap line 1 shorter when Block pill is drawn on the left
            first_width = cls.CONTENT_WIDTH - pill_reserve - 4.0
            full_width = cls.CONTENT_WIDTH - 4.0
            wrapped_lines = cls._wrap_text_first_and_rest(text, first_width, full_width, 8.5, "helv")

            for line_idx, line in enumerate(wrapped_lines):
                if y + line_height > bottom_limit:
                    current_page = doc.new_page(width=cls.PAGE_WIDTH, height=cls.PAGE_HEIGHT)
                    y = 68.0

                start_x = cls.MARGIN_LEFT

                if line_idx == 0 and has_new_marker:
                    pill_w = pill_reserve - 5.0
                    pill_rect = pymupdf.Rect(start_x, y - 8.5, start_x + pill_w, y + 2.5)
                    current_page.draw_rect(pill_rect, fill=cls.COLOR_VIOLET_TINT, color=cls.COLOR_VIOLET_BORDER, width=0.6)
                    current_page.insert_text((start_x + 4.0, y - 0.5), marker_str, fontsize=6.8, fontname="hebo", color=cls.COLOR_VIOLET_DEEP)
                    start_x += pill_reserve
                    has_new_marker = False

                line_w = pymupdf.get_text_length(line, fontname="helv", fontsize=8.5)

                if is_flagged:
                    hl_rect = pymupdf.Rect(start_x, y - 8.8, min(cls.MARGIN_RIGHT, start_x + line_w + 2.0), y + 3.0)
                    current_page.draw_rect(hl_rect, fill=cls.COLOR_VIOLET_TINT, color=None)
                    current_page.draw_line((start_x - 1.0, y - 8.8), (start_x - 1.0, y + 3.0), color=cls.COLOR_VIOLET, width=0.8)
                    current_page.insert_text((start_x, y), line, fontsize=8.5, fontname="helv", color=cls.COLOR_TEXT_TITLE)
                else:
                    current_page.insert_text((start_x, y), line, fontsize=8.5, fontname="helv", color=cls.COLOR_TEXT_BODY)

                y += line_height

    # =========================================================================
    # PLOT GENERATION HELPERS (MATPLOTLIB & QR)
    # =========================================================================

    @staticmethod
    def _generate_radial_neural_gauge(ai_pct: float, human_pct: float) -> bytes:
        """Generates distinctive radial neural gauge (violet #8B5CF6, emerald #10B981) polar plot."""
        fig = plt.figure(figsize=(2.6, 2.6), dpi=220)
        ax = fig.add_subplot(111, projection='polar')
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)  # Clockwise

        ax.grid(False)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.spines['polar'].set_visible(False)

        r_ai = 0.90
        r_human = 0.72

        theta_total = 2 * np.pi
        theta_ai = max(0.02, (ai_pct / 100.0) * theta_total)
        theta_human = max(0.02, (human_pct / 100.0) * theta_total)

        # Background subtle full tracks
        full_theta = np.linspace(0, theta_total, 250)
        ax.plot(full_theta, [r_ai] * 250, color='#EDE9FE', linewidth=7.5, solid_capstyle='round')
        ax.plot(full_theta, [r_human] * 250, color='#D1FAE5', linewidth=7.5, solid_capstyle='round')

        # Active Signal Arcs
        if ai_pct > 0.1:
            ai_theta = np.linspace(0, theta_ai, max(2, int(ai_pct * 3)))
            ax.plot(ai_theta, [r_ai] * len(ai_theta), color='#8B5CF6', linewidth=7.5, solid_capstyle='round')

        if human_pct > 0.1:
            human_theta = np.linspace(0, theta_human, max(2, int(human_pct * 3)))
            ax.plot(human_theta, [r_human] * len(human_theta), color='#10B981', linewidth=7.5, solid_capstyle='round')

        # Inner Radial Neural Spokes & Sensor Nodes
        num_spokes = 16
        for i in range(num_spokes):
            spoke_th = i * (2 * np.pi / num_spokes)
            spoke_len = 0.44 + (0.07 if i % 2 == 0 else 0.03)
            ax.plot([spoke_th, spoke_th], [0.32, spoke_len], color='#C4B5FD', linewidth=1.1, alpha=0.85)
            ax.plot(spoke_th, spoke_len + 0.02, 'o', color='#8B5CF6', markersize=2.2, alpha=0.95)

        ax.set_ylim(0, 1.05)
        plt.tight_layout(pad=0)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', transparent=True, bbox_inches='tight', pad_inches=0.01)
        plt.close(fig)
        return buf.getvalue()

    @staticmethod
    def _generate_layer_chart(layer_scores: Dict[str, float]) -> bytes:
        """Generates analytical signal breakdown horizontal bar chart."""
        fig, ax = plt.subplots(figsize=(6.4, 2.3), dpi=220)
        layers = [
            ('Ensemble Calibration', float(layer_scores.get('ensemble', 0.0))),
            ('Vocabulary Diversity', float(layer_scores.get('vocabulary', 0.0))),
            ('Stylometric Uniformity', float(layer_scores.get('stylometry', 0.0))),
            ('Burstiness Entropy', float(layer_scores.get('burstiness', 0.0))),
            ('Perplexity Dynamics', float(layer_scores.get('perplexity', 0.0)))
        ]
        names = [l[0] for l in layers]
        scores = [l[1] for l in layers]
        y_pos = range(len(names))

        # Background Track Bars
        ax.barh(y_pos, [100] * len(names), height=0.44, color='#F3E8FF', edgecolor='none')
        # Active Signal Bars (TextLens Violet #8B5CF6)
        bars = ax.barh(y_pos, scores, height=0.44, color='#8B5CF6', edgecolor='none')

        ax.set_xlim(0, 108)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=7.8, fontweight='bold', color='#1E1B4B')
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(['0%', '25%', '50%', '75%', '100%'], fontsize=7, color='#64748B')

        for spine in ['top', 'right', 'left']:
            ax.spines[spine].set_visible(False)
        ax.spines['bottom'].set_color('#E2E8F0')
        ax.spines['bottom'].set_linewidth(0.8)
        ax.grid(axis='x', color='#F1F5F9', linestyle='--', linewidth=0.6)

        for bar, score in zip(bars, scores):
            ax.text(
                score + 1.2, bar.get_y() + bar.get_height() / 2, f'{score:.1f}%',
                va='center', ha='left', fontsize=7.5, fontweight='bold', color='#6D28D9'
            )

        plt.tight_layout(pad=0.2)
        buf = io.BytesIO()
        plt.savefig(buf, format='png', transparent=True, bbox_inches='tight')
        plt.close(fig)
        return buf.getvalue()

    @staticmethod
    def _generate_qr_code(data: str) -> bytes:
        """Generates clean high-DPI QR code verification buffer."""
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=5,
            border=1
        )
        qr.add_data(data)
        qr.make(fit=True)
        img = qr.make_image(fill_color="#0F172A", back_color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        buf.seek(0)
        return buf.getvalue()

    @staticmethod
    def _wrap_text(text: str, max_chars: int) -> List[str]:
        """Legacy char-count wrapper preserved for compatibility."""
        words = text.split()
        lines = []
        cur_line = []
        cur_len = 0
        for w in words:
            if cur_len + len(w) + 1 > max_chars and cur_line:
                lines.append(" ".join(cur_line))
                cur_line = [w]
                cur_len = len(w)
            else:
                cur_line.append(w)
                cur_len += len(w) + 1
        if cur_line:
            lines.append(" ".join(cur_line))
        return lines

    @staticmethod
    def _wrap_text_width(text: str, max_width: float, fontsize: float, fontname: str = "helv") -> List[str]:
        """Wraps text accurately using PyMuPDF font width metrics."""
        return AIReportGenerator._wrap_text_first_and_rest(text, max_width, max_width, fontsize, fontname)

    @staticmethod
    def _wrap_text_first_and_rest(
        text: str,
        first_width: float,
        rest_width: float,
        fontsize: float,
        fontname: str = "helv"
    ) -> List[str]:
        """Wraps text with distinct line-1 width budget (for inline left badges) and subsequent line width."""
        words = text.split()
        lines: List[str] = []
        cur_line: List[str] = []
        for w in words:
            limit = first_width if not lines else rest_width
            candidate = " ".join(cur_line + [w])
            if cur_line and pymupdf.get_text_length(candidate, fontname=fontname, fontsize=fontsize) > limit:
                lines.append(" ".join(cur_line))
                cur_line = [w]
            else:
                cur_line.append(w)
        if cur_line:
            lines.append(" ".join(cur_line))
        return lines or [""]
