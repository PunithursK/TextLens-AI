"""
Comprehensive Automated Test Suite for TextLens AI Text Detector.
Tests Flask endpoints, PDF extraction, DOCX extraction, chunking,
model inference, database persistence, and report exports.
"""

import os
import io
import json
import unittest
import tempfile
import pymupdf
import docx
import app as app_module
from app import app
import database.db as db


class TextLensTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.client = app.test_client()

        cls.temp_dir = tempfile.TemporaryDirectory(prefix="textlens_tests_")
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

        db.init_db()

        # Create sample multi-page PDF
        cls.pdf_path = "test_sample_multipage.pdf"
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((50, 60), "Artificial intelligence and neural network systems have demonstrated remarkable generative capabilities across natural language processing tasks. Language models generate synthetic text by predicting token sequences based on contextual probability distributions.", fontsize=11)
        p2 = doc.new_page()
        p2.insert_text((50, 60), "The history of human literature spans thousands of years, originating with ancient cuneiform clay tablets in Mesopotamia. Human authors infuse their prose with nuanced subjective emotions, idiosyncratic cadence, and cultural lived experiences.", fontsize=11)
        doc.save(cls.pdf_path)
        doc.close()

        # Create sample DOCX with headings, paragraphs, and tables
        cls.docx_path = "test_sample_document.docx"
        d = docx.Document()
        d.add_heading("Autonomous Systems & Machine Ethics", level=1)
        d.add_paragraph("Machine learning algorithms process vast corpora of textual data to optimize statistical loss functions. Transformers utilize self-attention mechanisms to map dependencies between tokens.")
        d.add_heading("Empirical Evaluation Table", level=2)
        table = d.add_table(rows=2, cols=3)
        table.rows[0].cells[0].text = "Model"
        table.rows[0].cells[1].text = "Parameters"
        table.rows[0].cells[2].text = "Accuracy"
        table.rows[1].cells[0].text = "DistilRoBERTa"
        table.rows[1].cells[1].text = "82M"
        table.rows[1].cells[2].text = "88.21%"
        d.save(cls.docx_path)

    @classmethod
    def tearDownClass(cls):
        for f in [cls.pdf_path, cls.docx_path]:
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
        cls.temp_dir.cleanup()

    def test_01_homepage_and_dashboard_loads(self):
        """Test Homepage (GET /) and Dashboard (GET /dashboard) routes."""
        # 1. Homepage
        resp_home = self.client.get("/")
        self.assertEqual(resp_home.status_code, 200)
        self.assertIn(b"TextLens", resp_home.data)
        self.assertIn(b"90.93%", resp_home.data)

        # 2. Dashboard
        resp_dash = self.client.get("/dashboard")
        self.assertEqual(resp_dash.status_code, 200)
        self.assertIn(b"Analytics Dashboard", resp_dash.data)
        self.assertIn(b"Active Inference Engine", resp_dash.data)
        self.assertIn(b"90.93%", resp_dash.data)

    def test_02_text_detector_get_and_post(self):
        """Test Text Detector form analysis."""
        get_resp = self.client.get("/detector")
        self.assertEqual(get_resp.status_code, 200)
        self.assertIn(b"Real-Time Text Detector", get_resp.data)
        self.assertIn(b"text-input-editor", get_resp.data)

        # AI-heavy text
        ai_text = "Artificial intelligence and machine learning models analyze patterns in data to generate synthetic text outputs. Deep learning enables complex problem solving through transformer architectures."
        post_resp = self.client.post("/detector", data={"text": ai_text})
        self.assertEqual(post_resp.status_code, 200)
        self.assertIn(b"Analysis Results", post_resp.data)
        self.assertIn(b"Confidence", post_resp.data)

    def test_03_document_analyzer_pdf(self):
        """Test multi-page PDF upload, extraction, chunking, and analysis."""
        with open(self.pdf_path, "rb") as f:
            pdf_bytes = io.BytesIO(f.read())

        resp = self.client.post(
            "/document-analyzer",
            data={"file": (pdf_bytes, "sample_report.pdf")},
            content_type="multipart/form-data"
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Document Overview: sample_report.pdf", resp.data)
        self.assertIn(b"Page 1", resp.data)
        self.assertIn(b"Passage Breakdown", resp.data)
        self.assertIn(b"Download PDF", resp.data)

    def test_04_document_analyzer_docx(self):
        """Test DOCX upload, heading/paragraph/table extraction, and analysis."""
        with open(self.docx_path, "rb") as f:
            docx_bytes = io.BytesIO(f.read())

        resp = self.client.post(
            "/document-analyzer",
            data={"file": (docx_bytes, "sample_document.docx")},
            content_type="multipart/form-data"
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Document Overview: sample_document.docx", resp.data)
        self.assertIn(b"Autonomous Systems", resp.data)
        self.assertIn(b"Passage Breakdown", resp.data)

    def test_05_analysis_history_and_persistence(self):
        """Test SQLite history logging, viewing, and single deletion."""
        resp = self.client.get("/history")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Analysis History &amp; Report Library", resp.data)
        
        records = db.get_all_analyses(limit=5)
        self.assertTrue(len(records) > 0)
        sample_aid = records[0]["analysis_id"]

        # View specific record
        view_resp = self.client.get(f"/history/view/{sample_aid}")
        self.assertEqual(view_resp.status_code, 200)
        self.assertIn(b"Back to History", view_resp.data)
        self.assertIn(b"Export Report:", view_resp.data)

    def test_06_markdown_and_pdf_exports(self):
        """Test Markdown and PDF report generation and download endpoints."""
        records = db.get_all_analyses(limit=1)
        self.assertTrue(len(records) > 0)
        aid = records[0]["analysis_id"]

        # Export Markdown
        md_resp = self.client.get(f"/api/export/{aid}/markdown")
        self.assertEqual(md_resp.status_code, 200)
        self.assertIn(b"# TextLens Analysis Report", md_resp.data)
        self.assertIn(b"Executive Summary", md_resp.data)

        # Export PDF
        pdf_resp = self.client.get(f"/api/export/{aid}/pdf")
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertEqual(pdf_resp.content_type, "application/pdf")
        self.assertTrue(len(pdf_resp.data) > 1000)

    def test_07_model_performance_benchmarks(self):
        """Test Model Performance benchmarking page."""
        resp = self.client.get("/model-performance")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Model Benchmarks &amp; Evaluation", resp.data)
        self.assertIn(b"Confusion Matrix", resp.data)
        self.assertIn(b"89.74%", resp.data)
        self.assertIn(b"90.93%", resp.data)
        self.assertIn(b"5-Layer Analytical Framework", resp.data)
        self.assertIn(b"74 Features", resp.data)
        self.assertNotIn(b"DrillBit", resp.data)

    def test_08_settings_page(self):
        """Test Settings page has user-focused sections and NO hardware diagnostics."""
        resp = self.client.get("/settings")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Settings &amp; Personalization", resp.data)
        self.assertIn(b"Appearance &amp; Theme", resp.data)
        self.assertIn(b"Data Storage &amp; History Retention", resp.data)
        # Verify hardware section is completely removed
        self.assertNotIn(b"RTX 3050", resp.data)
        self.assertNotIn(b"Hardware &amp; Execution", resp.data)
        self.assertNotIn(b"NVIDIA", resp.data)

    def test_09_api_endpoint(self):
        """Test REST API endpoint /api/analyze-text."""
        payload = {"text": "In a distant galaxy, astronomers observed a rare cosmic phenomenon involving two colliding black holes and gravitational waves."}
        resp = self.client.post("/api/analyze-text", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("overall_prediction", data)
        self.assertIn("ai_percentage", data)
        self.assertIn("human_percentage", data)
        self.assertIn("uncertain_percentage", data)
        self.assertIn("confidence", data)

    def test_10_unsupported_file_formats_rejected(self):
        """Test that all non-PDF/DOCX file formats are rejected with exact error message."""
        unsupported_files = [
            ("sample.txt", b"Plain text content here."),
            ("sample.doc", b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1Legacy Word Document"),
            ("sample.docm", b"Macro enabled word doc content"),
            ("sample.xlsx", b"Spreadsheet content"),
            ("sample.pptx", b"Presentation content"),
            ("sample.zip", b"PK\x05\x06" + b"\x00" * 18),
            ("sample.png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"),
            ("sample.jpg", b"\xff\xd8\xff\xe0\x00\x10JFIF"),
            ("sample.exe", b"MZ\x90\x00\x03\x00\x00\x00"),
        ]

        expected_msg = b"File format not supported. Please upload a PDF or DOCX file."

        for filename, content in unsupported_files:
            resp = self.client.post(
                "/document-analyzer",
                data={"file": (io.BytesIO(content), filename)},
                content_type="multipart/form-data",
                follow_redirects=True
            )
            self.assertEqual(resp.status_code, 200)
            self.assertIn(expected_msg, resp.data, f"Failed to reject unsupported file: {filename}")

    def test_11_spoofed_file_types_rejected(self):
        """Test that spoofed/corrupted files with PDF/DOCX extensions are caught and rejected."""
        expected_msg = b"File format not supported. Please upload a PDF or DOCX file."

        # 1. Plain text masquerading as PDF (.pdf)
        fake_pdf = ("fake_document.pdf", b"This is plain text with no PDF header.")
        resp1 = self.client.post(
            "/document-analyzer",
            data={"file": (io.BytesIO(fake_pdf[1]), fake_pdf[0])},
            content_type="multipart/form-data",
            follow_redirects=True
        )
        self.assertEqual(resp1.status_code, 200)
        self.assertIn(expected_msg, resp1.data, "Failed to reject fake PDF without magic bytes")

        # 2. Generic ZIP masquerading as DOCX (.docx)
        fake_docx_buf = io.BytesIO()
        import zipfile
        with zipfile.ZipFile(fake_docx_buf, 'w') as zf:
            zf.writestr("test.txt", "not a word document")
        fake_docx_bytes = fake_docx_buf.getvalue()

        resp2 = self.client.post(
            "/document-analyzer",
            data={"file": (io.BytesIO(fake_docx_bytes), "fake_doc.docx")},
            content_type="multipart/form-data",
            follow_redirects=True
        )
        self.assertEqual(resp2.status_code, 200)
        self.assertIn(expected_msg, resp2.data, "Failed to reject fake DOCX lacking Word OpenXML structures")

    def test_12_help_page_loads(self):
        """Test Help & Support page."""
        resp = self.client.get("/help")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Help &amp; Documentation Center", resp.data)
        self.assertIn(b"Frequently Asked Questions", resp.data)

    def test_13_clear_history_workflow(self):
        """Test Clear History via AJAX and verify complete deletion."""
        # Ensure at least 1 record exists
        self.client.post("/detector", data={"text": "Temporary sample text for testing history deletion."})
        records_before = db.get_all_analyses()
        self.assertTrue(len(records_before) > 0)

        # Trigger AJAX Clear History
        resp = self.client.post(
            "/history/clear",
            headers={"Accept": "application/json", "X-Requested-With": "XMLHttpRequest"}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("success"))
        self.assertEqual(data.get("message"), "Analysis history cleared successfully.")

        # Verify DB is now completely cleared
        records_after = db.get_all_analyses()
        self.assertEqual(len(records_after), 0)

        # Verify new analysis can be saved after clearing
        self.client.post("/detector", data={"text": "Brand new post-clear analysis text."})
        records_new = db.get_all_analyses()
        self.assertEqual(len(records_new), 1)

    def test_14_export_history_json(self):
        """Test JSON export of analysis history."""
        resp = self.client.get("/api/history/export-json")
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("application", data)
        self.assertIn("records", data)


if __name__ == "__main__":
    unittest.main()
