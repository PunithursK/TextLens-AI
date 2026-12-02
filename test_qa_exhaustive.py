"""
Comprehensive QA and Automated Verification Test Suite for TextLens AI Upgrade.
Covers all 7 verification requirements specified by the Testing & QA Specialist Brief.
"""

import os
import io
import json
import time
import zipfile
import unittest
import tempfile
import os
import pymupdf
import docx

import app as app_module
from app import app, EXPORTS_FOLDER, UPLOAD_FOLDER
import database as db
import document_processor as dp
from services.model_service import ModelService


class TextLensQASuite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.client = app.test_client()

        cls.temp_dir = tempfile.TemporaryDirectory(prefix="textlens_qa_tests_")
        cls.original_db_path = db.DB_PATH
        cls.original_upload_folder = app_module.UPLOAD_FOLDER
        cls.original_exports_folder = app_module.EXPORTS_FOLDER
        db.DB_PATH = os.path.join(cls.temp_dir.name, "textlens.db")
        app_module.UPLOAD_FOLDER = os.path.join(cls.temp_dir.name, "uploads")
        app_module.EXPORTS_FOLDER = os.path.join(app_module.UPLOAD_FOLDER, "exports")
        os.makedirs(app_module.EXPORTS_FOLDER, exist_ok=True)
        app.config["UPLOAD_FOLDER"] = app_module.UPLOAD_FOLDER
        app_module.doc_extractor.upload_folder = app_module.UPLOAD_FOLDER
        app_module.doc_processor.upload_folder = app_module.UPLOAD_FOLDER
        globals()["UPLOAD_FOLDER"] = app_module.UPLOAD_FOLDER
        globals()["EXPORTS_FOLDER"] = app_module.EXPORTS_FOLDER

        db.init_db()
        db.delete_all_analyses()

        # Generate sample valid PDF
        cls.valid_pdf_path = "qa_valid_sample.pdf"
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text(
            (50, 60),
            "Artificial neural architectures represent a fundamental paradigm shift in contextual natural language modeling.",
            fontsize=11
        )
        p2 = doc.new_page()
        p2.insert_text(
            (50, 60),
            "Historical linguistic development reflects centuries of gradual cultural evolution across diverse civilizations.",
            fontsize=11
        )
        doc.save(cls.valid_pdf_path)
        doc.close()

        # Generate sample valid DOCX
        cls.valid_docx_path = "qa_valid_sample.docx"
        d = docx.Document()
        d.add_heading("Forensic Textual Analysis", level=1)
        d.add_paragraph("Machine learning classifiers evaluate term frequency and burstiness indicators across document paragraphs.")
        table = d.add_table(rows=2, cols=2)
        table.rows[0].cells[0].text = "Metric"
        table.rows[0].cells[1].text = "Value"
        table.rows[1].cells[0].text = "Recall"
        table.rows[1].cells[1].text = "92.4%"
        d.save(cls.valid_docx_path)

    @classmethod
    def tearDownClass(cls):
        for f in [cls.valid_pdf_path, cls.valid_docx_path]:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except Exception:
                    pass
        db.DB_PATH = cls.original_db_path
        app_module.UPLOAD_FOLDER = cls.original_upload_folder
        app_module.EXPORTS_FOLDER = cls.original_exports_folder
        app.config["UPLOAD_FOLDER"] = cls.original_upload_folder
        app_module.doc_extractor.upload_folder = cls.original_upload_folder
        app_module.doc_processor.upload_folder = cls.original_upload_folder
        globals()["UPLOAD_FOLDER"] = cls.original_upload_folder
        globals()["EXPORTS_FOLDER"] = cls.original_exports_folder
        cls.temp_dir.cleanup()

    # =========================================================================
    # CHECKLIST ITEM 2: Test Every Page Route via Automated Client Tests
    # =========================================================================

    def test_route_01_home(self):
        """GET / (Home)"""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"TextLens", resp.data)

    def test_route_02_dashboard(self):
        """GET /dashboard (Dashboard)"""
        resp = self.client.get("/dashboard")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Analytics Dashboard", resp.data)

    def test_route_03_detector_get(self):
        """GET /detector (Text Detector)"""
        resp = self.client.get("/detector")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Real-Time Text Detector", resp.data)

    def test_route_04_detector_post(self):
        """POST /detector (Text Detector Submission)"""
        resp = self.client.post("/detector", data={
            "text": "Deep neural networks generate syntactically plausible sentences with statistical token distributions."
        })
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Analysis Results", resp.data)

    def test_route_05_document_analyzer_get(self):
        """GET /document-analyzer (Document Analyzer)"""
        resp = self.client.get("/document-analyzer")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Document Forensics", resp.data)

    def test_route_06_document_analyzer_post_pdf(self):
        """POST /document-analyzer with PDF"""
        with open(self.valid_pdf_path, "rb") as f:
            resp = self.client.post(
                "/document-analyzer",
                data={"file": (io.BytesIO(f.read()), "test_document.pdf")},
                content_type="multipart/form-data"
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Document Overview", resp.data)
        self.assertIn(b"Passage Breakdown", resp.data)

    def test_route_07_document_analyzer_post_docx(self):
        """POST /document-analyzer with DOCX"""
        with open(self.valid_docx_path, "rb") as f:
            resp = self.client.post(
                "/document-analyzer",
                data={"file": (io.BytesIO(f.read()), "test_document.docx")},
                content_type="multipart/form-data"
            )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Document Overview", resp.data)
        self.assertIn(b"Forensic Textual Analysis", resp.data)

    def test_route_08_history_get(self):
        """GET /history (Analysis History)"""
        resp = self.client.get("/history")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Analysis History", resp.data)

    def test_route_09_history_view(self):
        """GET /history/view/<id> (Record View)"""
        records = db.get_all_analyses()
        self.assertTrue(len(records) > 0, "Expected at least one record from earlier tests")
        aid = records[0]["analysis_id"]

        resp = self.client.get(f"/history/view/{aid}")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Back to History", resp.data)

    def test_route_10_history_delete_form(self):
        """POST /history/delete/<id> (Single Delete via Standard Form Redirect)"""
        aid = f"del_form_{os.urandom(4).hex()}"
        db.save_analysis(
            analysis_id=aid,
            input_type="text",
            document_name="Form Delete Target",
            word_count=20,
            char_count=100,
            ai_percentage=80.0,
            human_percentage=20.0,
            uncertain_percentage=0.0,
            overall_prediction="AI-WRITTEN",
            confidence=85.0,
            model_version="TextLens v2.0",
            passages_count=1,
            details={"analysis_id": aid, "chunks": []}
        )
        export_file = os.path.join(EXPORTS_FOLDER, f"TextLens_Report_{aid}_temp.pdf")
        with open(export_file, "w") as f:
            f.write("test report artifact")
        self.assertTrue(os.path.exists(export_file))

        resp = self.client.post(f"/history/delete/{aid}", follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Analysis record deleted successfully.", resp.data)
        self.assertIsNone(db.get_analysis_by_id(aid))
        self.assertFalse(os.path.exists(export_file))

    def test_route_11_history_delete_ajax(self):
        """POST /history/delete/<id> (Single Delete via AJAX JSON)"""
        aid = f"del_ajax_{os.urandom(4).hex()}"
        db.save_analysis(
            analysis_id=aid,
            input_type="text",
            document_name="AJAX Delete Target",
            word_count=20,
            char_count=100,
            ai_percentage=10.0,
            human_percentage=90.0,
            uncertain_percentage=0.0,
            overall_prediction="HUMAN-WRITTEN",
            confidence=90.0,
            model_version="TextLens v2.0",
            passages_count=1,
            details={"analysis_id": aid, "chunks": []}
        )
        export_file = os.path.join(EXPORTS_FOLDER, f"TextLens_Report_{aid}_temp.md")
        with open(export_file, "w") as f:
            f.write("test markdown artifact")
        self.assertTrue(os.path.exists(export_file))

        resp = self.client.post(
            f"/history/delete/{aid}",
            headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("success"))
        self.assertIsNone(db.get_analysis_by_id(aid))
        self.assertFalse(os.path.exists(export_file))

    def test_route_12_history_clear_form(self):
        """POST /history/clear (Clear History via Standard Form Redirect)"""
        # Seed record
        aid = f"clear_seed_{os.urandom(4).hex()}"
        db.save_analysis(
            analysis_id=aid,
            input_type="text",
            document_name="Clear Seed",
            word_count=15,
            char_count=80,
            ai_percentage=50.0,
            human_percentage=50.0,
            uncertain_percentage=0.0,
            overall_prediction="UNCERTAIN",
            confidence=50.0,
            model_version="TextLens v2.0",
            passages_count=1,
            details={"analysis_id": aid, "chunks": []}
        )
        export_file = os.path.join(EXPORTS_FOLDER, f"seed_{aid}.pdf")
        with open(export_file, "w") as f:
            f.write("dummy")

        resp = self.client.post("/history/clear", follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Analysis history cleared successfully.", resp.data)
        self.assertEqual(len(db.get_all_analyses()), 0)
        self.assertFalse(os.path.exists(export_file))

    def test_route_13_history_clear_ajax(self):
        """POST /history/clear (Clear History via AJAX JSON)"""
        # Seed record
        aid = f"clear_ajax_seed_{os.urandom(4).hex()}"
        db.save_analysis(
            analysis_id=aid,
            input_type="text",
            document_name="Clear Seed AJAX",
            word_count=15,
            char_count=80,
            ai_percentage=50.0,
            human_percentage=50.0,
            uncertain_percentage=0.0,
            overall_prediction="UNCERTAIN",
            confidence=50.0,
            model_version="TextLens v2.0",
            passages_count=1,
            details={"analysis_id": aid, "chunks": []}
        )
        export_file = os.path.join(EXPORTS_FOLDER, f"seed_ajax_{aid}.pdf")
        with open(export_file, "w") as f:
            f.write("dummy")

        resp = self.client.post(
            "/history/clear",
            headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("success"))
        self.assertEqual(data.get("message"), "Analysis history cleared successfully.")
        self.assertEqual(len(db.get_all_analyses()), 0)
        self.assertFalse(os.path.exists(export_file))

    def test_route_14_model_performance(self):
        """GET /model-performance (Model Benchmarks)"""
        resp = self.client.get("/model-performance")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Model Benchmarks", resp.data)
        self.assertIn(b"Confusion Matrix", resp.data)

    def test_route_15_settings_get(self):
        """GET /settings (Settings & Personalization)"""
        resp = self.client.get("/settings")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Settings &amp; Personalization", resp.data)

    def test_route_16_settings_post_form(self):
        """POST /settings via Form submission"""
        resp = self.client.post("/settings", data={
            "theme": "dark",
            "font_size": "large"
        }, follow_redirects=True)
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Settings updated successfully.", resp.data)

    def test_route_17_settings_post_json(self):
        """POST /settings via JSON/AJAX"""
        resp = self.client.post(
            "/settings",
            json={"theme": "light", "font_size": "standard", "high_contrast": "false"},
            headers={"Accept": "application/json"}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("success"))
        self.assertEqual(data.get("message"), "Settings updated successfully.")

    def test_route_18_help(self):
        """GET /help (Help & Documentation)"""
        resp = self.client.get("/help")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Help &amp; Documentation", resp.data)

    def test_route_18_help_faq_accordion_integrity(self):
        """Verify FAQ accordion DOM integrity, CSS rules, and single-binding JavaScript."""
        resp = self.client.get("/help")
        self.assertEqual(resp.status_code, 200)
        html = resp.data.decode("utf-8")

        # 1. Verify all 6 FAQ questions exist in the HTML
        self.assertIn("How does TextLens detect AI-generated text under the hood?", html)
        self.assertIn("How are submitted documents and analysis history stored?", html)
        self.assertIn("Which document file formats are supported and why are others rejected?", html)
        self.assertIn("What is the empirical detection accuracy of TextLens?", html)
        self.assertIn("Can TextLens provide 100% definitive proof of AI generation?", html)
        self.assertIn("How do I export, download, or clear my analysis history?", html)

        # 2. Verify all 6 accordion-item and accordion-header elements exist
        self.assertEqual(html.count('class="accordion-item'), 6)
        self.assertEqual(html.count('class="accordion-header"'), 6)
        self.assertEqual(html.count('class="accordion-content"'), 6)

        # 3. Verify CSS defines .accordion-item.open .accordion-content for automatic smooth display
        self.assertIn(".accordion-item.open .accordion-content", html)

        # 4. Verify no duplicate script tag exists at bottom of help.html
        self.assertNotIn("// Interactive FAQ Accordion Controller", html)

        # 5. Verify main.js contains the singleton guard _faqBound and reflow logic
        with open("static/js/main.js", "r", encoding="utf-8") as f:
            js = f.read()
        self.assertIn("initFaqAccordion", js)
        self.assertIn("_faqBound", js)
        self.assertIn("content.style.maxHeight", js)

    def test_route_19_api_analyze_text(self):
        """POST /api/analyze-text (REST API)"""
        resp = self.client.post(
            "/api/analyze-text",
            json={"text": "Algorithmic decision making in automated systems involves probabilistic thresholding."}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("overall_prediction", data)
        self.assertIn("ai_percentage", data)
        self.assertIn("human_percentage", data)
        self.assertIn("uncertain_percentage", data)
        self.assertIn("confidence", data)
        self.assertIn("chunks", data)

    def test_route_20_api_history_export_json(self):
        """GET /api/history/export-json (JSON export)"""
        # Ensure a record exists
        self.client.post("/detector", data={"text": "Sample text for JSON export."})
        resp = self.client.get("/api/history/export-json")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.content_type, "application/json")
        self.assertIn("attachment; filename=textlens_history_export.json", resp.headers.get("Content-Disposition", ""))
        data = resp.get_json()
        self.assertIn("records", data)
        self.assertIn("total_records", data)

    def test_route_21_api_export_markdown(self):
        """GET /api/export/<id>/markdown (Markdown Report export)"""
        records = db.get_all_analyses()
        self.assertTrue(len(records) > 0)
        aid = records[0]["analysis_id"]

        resp = self.client.get(f"/api/export/{aid}/markdown")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.content_type, "text/markdown; charset=utf-8")
        self.assertIn(b"TextLens Analysis Report", resp.data)

    def test_route_22_api_export_pdf(self):
        """GET /api/export/<id>/pdf (PDF Report export)"""
        records = db.get_all_analyses()
        self.assertTrue(len(records) > 0)
        aid = records[0]["analysis_id"]

        resp = self.client.get(f"/api/export/{aid}/pdf")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.content_type, "application/pdf")
        self.assertTrue(resp.data.startswith(b"%PDF-"))

    # =========================================================================
    # CHECKLIST ITEM 3: Test Strict File Validation
    # =========================================================================

    def test_strict_validation_unsupported_extensions(self):
        """Test unsupported files (.txt, .xlsx, .pptx, .zip, .png, .jpg, .doc, .exe) rejected with exact message."""
        expected_msg = b"File format not supported. Please upload a PDF or DOCX file."

        unsupported_files = [
            ("document.txt", b"Plain text file content here."),
            ("spreadsheet.xlsx", b"PK\x03\x04[Content_Types].xml fake excel content"),
            ("presentation.pptx", b"PK\x03\x04ppt/presentation.xml fake powerpoint content"),
            ("archive.zip", b"PK\x05\x06" + b"\x00" * 18),
            ("picture.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"),
            ("photo.jpg", b"\xff\xd8\xff\xe0\x00\x10JFIF"),
            ("legacy.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1Old binary word doc"),
            ("program.exe", b"MZ\x90\x00\x03\x00\x00\x00Executable binary"),
        ]

        for filename, content in unsupported_files:
            resp = self.client.post(
                "/document-analyzer",
                data={"file": (io.BytesIO(content), filename)},
                content_type="multipart/form-data",
                follow_redirects=True
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn(
                expected_msg,
                resp.data,
                f"Unsupported file {filename} did not trigger expected rejection message!"
            )

    def test_strict_validation_spoofed_files(self):
        """Test spoofed files (plain text or non-OpenXML zip with .pdf / .docx extension) caught and rejected."""
        expected_msg = b"File format not supported. Please upload a PDF or DOCX file."

        # 1. Plain text with .pdf extension
        fake_pdf = b"Plain ASCII text claiming to be a PDF."
        resp1 = self.client.post(
            "/document-analyzer",
            data={"file": (io.BytesIO(fake_pdf), "spoofed.pdf")},
            content_type="multipart/form-data",
            follow_redirects=True
        )
        self.assertEqual(resp1.status_code, 200)
        self.assertIn(expected_msg, resp1.data, "Spoofed text.pdf not rejected!")

        # 2. Plain text with .docx extension
        fake_docx = b"Plain ASCII text claiming to be a DOCX document."
        resp2 = self.client.post(
            "/document-analyzer",
            data={"file": (io.BytesIO(fake_docx), "spoofed_text.docx")},
            content_type="multipart/form-data",
            follow_redirects=True
        )
        self.assertEqual(resp2.status_code, 200)
        self.assertIn(expected_msg, resp2.data, "Spoofed text.docx not rejected!")

        # 3. Arbitrary ZIP with .docx extension lacking Word XML structure
        zip_buf = io.BytesIO()
        with zipfile.ZipFile(zip_buf, "w") as zf:
            zf.writestr("notes.txt", "just a zip file with random files inside")
        resp3 = self.client.post(
            "/document-analyzer",
            data={"file": (io.BytesIO(zip_buf.getvalue()), "spoofed_zip.docx")},
            content_type="multipart/form-data",
            follow_redirects=True
        )
        self.assertEqual(resp3.status_code, 200)
        self.assertIn(expected_msg, resp3.data, "Spoofed zip.docx lacking word/document.xml not rejected!")

        # 4. Corrupted empty PDF
        resp4 = self.client.post(
            "/document-analyzer",
            data={"file": (io.BytesIO(b""), "empty.pdf")},
            content_type="multipart/form-data",
            follow_redirects=True
        )
        self.assertEqual(resp4.status_code, 200)
        # Empty file triggers "No file selected" or rejection
        self.assertTrue(b"No file selected" in resp4.data or expected_msg in resp4.data)

    # =========================================================================
    # CHECKLIST ITEM 4: Test Clear History Functionality (SQLite + Exports Purge)
    # =========================================================================

    def test_clear_history_complete_purge(self):
        """Verify Clear History completely truncates SQLite table and removes all report files in uploads/exports/."""
        # 1. Populate DB with multiple analyses
        for i in range(3):
            aid = f"purge_test_{i}_{os.urandom(3).hex()}"
            db.save_analysis(
                analysis_id=aid,
                input_type="pdf" if i % 2 == 0 else "text",
                document_name=f"Purge Sample Doc {i}",
                word_count=50 + i * 10,
                char_count=300 + i * 50,
                ai_percentage=75.0,
                human_percentage=25.0,
                uncertain_percentage=0.0,
                overall_prediction="AI-WRITTEN",
                confidence=80.0,
                model_version="TextLens v2.0",
                passages_count=2,
                details={"analysis_id": aid, "chunks": [{"chunk_id": 1, "text": "sample"}]}
            )
            # Create corresponding report files
            pdf_path = os.path.join(EXPORTS_FOLDER, f"TextLens_Report_{aid}_doc.pdf")
            md_path = os.path.join(EXPORTS_FOLDER, f"TextLens_Report_{aid}_doc.md")
            with open(pdf_path, "w") as f:
                f.write("mock pdf")
            with open(md_path, "w") as f:
                f.write("mock md")

        # Plant orphan file
        orphan_path = os.path.join(EXPORTS_FOLDER, "orphan_report.pdf")
        with open(orphan_path, "w") as f:
            f.write("orphan")

        # Verify populated
        self.assertGreaterEqual(len(db.get_all_analyses()), 3)
        self.assertGreaterEqual(len(os.listdir(EXPORTS_FOLDER)), 4)

        # Trigger Clear History via AJAX
        resp = self.client.post(
            "/history/clear",
            headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("success"))
        self.assertEqual(data.get("message"), "Analysis history cleared successfully.")

        # Verify SQLite table is completely empty
        self.assertEqual(len(db.get_all_analyses()), 0)
        stats = db.get_stats()
        self.assertEqual(stats["total_analyses"], 0)
        self.assertEqual(stats["total_words"], 0)

        # Verify all files in uploads/exports/ are removed
        export_files = os.listdir(EXPORTS_FOLDER)
        self.assertEqual(len(export_files), 0, f"Expected 0 export files, found: {export_files}")

    # =========================================================================
    # CHECKLIST ITEM 5: Verify Settings Page (No Hardware & 7 User Sections)
    # =========================================================================

    def test_settings_zero_hardware_telemetry(self):
        """Verify NO hardware, GPU, RTX 3050, AMD Radeon, CPU cores, RAM, or nvidia-smi appear anywhere."""
        resp = self.client.get("/settings")
        self.assertEqual(resp.status_code, 200)
        content_lower = resp.data.lower()

        forbidden_hardware_terms = [
            b"rtx 3050",
            b"rtx",
            b"gtx",
            b"geforce",
            b"nvidia-smi",
            b"nvidia",
            b"amd radeon",
            b"cuda",
            b"vram",
            b"cpu core",
            b"hardware &amp; execution",
            b"hardware & execution",
            b"hardware diagnostics",
            b"gpu",
            b"ram usage",
        ]

        for term in forbidden_hardware_terms:
            self.assertNotIn(
                term,
                content_lower,
                f"Forbidden hardware telemetry term '{term.decode()}' found in Settings HTML response!"
            )

    def test_settings_7_user_preference_sections(self):
        """Verify all 7 user preference sections are present."""
        resp = self.client.get("/settings")
        self.assertEqual(resp.status_code, 200)
        html = resp.data.decode("utf-8")

        sections = [
            ("Appearance &amp; Theme", 'id="section-appearance"'),
            ("Analysis Preferences", 'id="section-analysis"'),
            ("Privacy &amp; Local Data", 'id="section-privacy"'),
            ("Notifications", 'id="section-notifications"'),
            ("Reports &amp; Export", 'id="section-reports"'),
            ("Accessibility", 'id="section-accessibility"'),
            ("About TextLens", 'id="section-about"'),
        ]

        for label, marker in sections:
            self.assertIn(marker, html, f"Section '{label}' missing element id in Settings page!")
            self.assertIn(label, html, f"Section label '{label}' missing in Settings page!")

    # =========================================================================
    # CHECKLIST ITEM 6: Check Theme and Accessibility Attributes
    # =========================================================================

    def test_theme_and_accessibility_attributes_html_and_css(self):
        """Verify data-theme, data-font-size, data-contrast, data-reduced-motion in templates, CSS, and JS."""
        # 1. Base template check
        base_resp = self.client.get("/")
        html = base_resp.data.decode("utf-8")
        self.assertIn('data-theme="dark"', html)
        self.assertIn('data-font-size="standard"', html)
        self.assertIn('data-layout="comfortable"', html)

        # 2. CSS stylesheet verification
        css_path = os.path.join(app.root_path, "static", "css", "style.css")
        self.assertTrue(os.path.exists(css_path))
        with open(css_path, "r", encoding="utf-8") as f:
            css_content = f.read()

        self.assertIn('[data-theme="dark"]', css_content)
        self.assertIn('[data-font-size="standard"]', css_content)
        self.assertIn('[data-font-size="large"]', css_content)
        self.assertIn('[data-font-size="xlarge"]', css_content)
        self.assertIn('[data-reduced-motion="true"]', css_content)

        # 3. JavaScript engine verification
        js_path = os.path.join(app.root_path, "static", "js", "main.js")
        self.assertTrue(os.path.exists(js_path))
        with open(js_path, "r", encoding="utf-8") as f:
            js_content = f.read()

        self.assertIn("data-theme", js_content)
        self.assertIn("data-font-size", js_content)
        self.assertIn("data-contrast", js_content)
        self.assertIn("data-reduced-motion", js_content)
        self.assertIn("data-focus-rings", js_content)

    def test_dark_mode_fouc_elimination(self):
        """Verify complete elimination of dark mode FOUC (flash of unstyled content) across templates, CSS, and JS."""
        # 1. Base template structure & inline anti-FOUC script
        base_resp = self.client.get("/")
        html = base_resp.data.decode("utf-8")
        
        # Verify script is before any stylesheet link
        script_idx = html.find("localStorage.getItem('textlens_theme')")
        link_idx = html.find("rel=\"stylesheet\"")
        self.assertNotEqual(script_idx, -1, "Anti-FOUC script must be present in HTML head")
        self.assertNotEqual(link_idx, -1, "Stylesheet link must be present in HTML head")
        self.assertLess(script_idx, link_idx, "Anti-FOUC script must execute BEFORE any stylesheet link is parsed")

        # Verify synchronous inline logic
        self.assertIn("document.documentElement.setAttribute('data-theme', effectiveTheme)", html)
        self.assertIn("document.documentElement.style.backgroundColor", html)
        self.assertIn("prefers-color-scheme: dark", html)

        # 2. CSS verification
        css_path = os.path.join(app.root_path, "static", "css", "style.css")
        with open(css_path, "r", encoding="utf-8") as f:
            css_content = f.read()

        # Root background-color declaration
        self.assertIn("background-color: var(--bg-page);", css_content)
        
        # Ensure body does NOT animate background-color on initial page load
        # (Must not have transition: background-color inside body rule)
        body_block = css_content.split("body {")[1].split("}")[0]
        self.assertNotIn("transition: background-color", body_block, "Initial body rule must NOT have background-color transition")

        # Theme transition class for active toggles
        self.assertIn("html.theme-transition", css_content)
        
        # Explicit component dark backgrounds
        self.assertIn('[data-theme="dark"] .main-nav', css_content)
        self.assertIn('[data-theme="dark"] .card', css_content)
        self.assertIn('[data-theme="dark"] .stat-box', css_content)
        self.assertIn('[data-theme="dark"] .data-table', css_content)
        self.assertIn('[data-theme="dark"] .form-input', css_content)
        self.assertIn('[data-theme="dark"] .modal-dialog', css_content)

        # 3. JavaScript verification
        js_path = os.path.join(app.root_path, "static", "js", "main.js")
        with open(js_path, "r", encoding="utf-8") as f:
            js_content = f.read()

        self.assertIn("switchThemeWithTransition", js_content)
        self.assertIn("theme-transition", js_content)


if __name__ == "__main__":
    unittest.main()
