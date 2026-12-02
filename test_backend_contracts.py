"""
Dedicated Backend Contract and API Test Suite for TextLens AI Text Detector.
Audits and verifies:
1. Every route in app.py (Home, Dashboard, Detector, Document Analyzer, History, View, Delete, Clear, Exports, Model Performance, Settings, Help, Analyze-Text).
2. database.py contract: delete_all_analyses, delete_analysis, get_all_analyses, get_stats, chunk queries.
3. document_processor.py: strict validation, rejection error message for genuine vs fake vs non-pdf/docx.
4. Clear History deleting both SQLite records and orphan export files in uploads/exports/.
5. Model loading and inference.
6. Zero hardware telemetry in settings context and template.
"""

import os
import io
import json
import zipfile
import unittest
import tempfile
import pymupdf
import docx

import app as app_module
from app import app, EXPORTS_FOLDER
import database as db
import document_processor as dp
from services.model_service import ModelService


class BackendContractsTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        app.config["WTF_CSRF_ENABLED"] = False
        cls.client = app.test_client()

        cls.temp_dir = tempfile.TemporaryDirectory(prefix="textlens_backend_tests_")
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
        globals()["EXPORTS_FOLDER"] = app_module.EXPORTS_FOLDER

        db.init_db()
        db.delete_all_analyses()

        # Create valid sample PDF
        cls.valid_pdf_path = "test_valid_doc.pdf"
        doc = pymupdf.open()
        p = doc.new_page()
        p.insert_text((50, 60), "Artificial intelligence algorithms process extensive linguistic data to predict context.", fontsize=11)
        doc.save(cls.valid_pdf_path)
        doc.close()

        # Create valid sample DOCX
        cls.valid_docx_path = "test_valid_doc.docx"
        d = docx.Document()
        d.add_heading("Automated Linguistic Forensics", level=1)
        d.add_paragraph("Machine learning text classifiers employ sublinear term frequency calculations to identify synthetic syntax.")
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
        globals()["EXPORTS_FOLDER"] = cls.original_exports_folder
        cls.temp_dir.cleanup()

    # -------------------------------------------------------------
    # 1. Route Audits in app.py
    # -------------------------------------------------------------

    def test_01_home_route(self):
        """Verify GET /"""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"TextLens", resp.data)

    def test_02_dashboard_route(self):
        """Verify GET /dashboard"""
        resp = self.client.get("/dashboard")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Analytics Dashboard", resp.data)

    def test_03_detector_route_get_and_post(self):
        """Verify GET & POST /detector"""
        get_resp = self.client.get("/detector")
        self.assertEqual(get_resp.status_code, 200)

        post_resp = self.client.post("/detector", data={
            "text": "The transformer architecture relies upon self-attention mechanisms to determine contextual representations."
        })
        self.assertEqual(post_resp.status_code, 200)
        self.assertIn(b"Analysis Results", post_resp.data)

    def test_04_document_analyzer_pdf_and_docx(self):
        """Verify GET & POST /document-analyzer"""
        get_resp = self.client.get("/document-analyzer")
        self.assertEqual(get_resp.status_code, 200)

        with open(self.valid_pdf_path, "rb") as f:
            pdf_resp = self.client.post(
                "/document-analyzer",
                data={"file": (io.BytesIO(f.read()), "sample.pdf")},
                content_type="multipart/form-data"
            )
        self.assertEqual(pdf_resp.status_code, 200)
        self.assertIn(b"Document Overview", pdf_resp.data)

        with open(self.valid_docx_path, "rb") as f:
            docx_resp = self.client.post(
                "/document-analyzer",
                data={"file": (io.BytesIO(f.read()), "sample.docx")},
                content_type="multipart/form-data"
            )
        self.assertEqual(docx_resp.status_code, 200)
        self.assertIn(b"Document Overview", docx_resp.data)

    def test_05_history_routes(self):
        """Verify GET /history, GET /history/view/<id>"""
        resp = self.client.get("/history")
        self.assertEqual(resp.status_code, 200)

        records = db.get_all_analyses()
        self.assertTrue(len(records) > 0)
        aid = records[0]["analysis_id"]

        view_resp = self.client.get(f"/history/view/{aid}")
        self.assertEqual(view_resp.status_code, 200)
        self.assertIn(b"Back to History", view_resp.data)

    def test_06_delete_history_item_ajax(self):
        """Verify POST /history/delete/<id> with AJAX and file cleanup"""
        # Create an analysis and mock an export file
        aid = f"txt_testdel_{os.urandom(4).hex()}"
        db.save_analysis(
            analysis_id=aid,
            input_type="text",
            document_name="Test Deletion Document",
            word_count=50,
            char_count=300,
            ai_percentage=90.0,
            human_percentage=10.0,
            uncertain_percentage=0.0,
            overall_prediction="AI-WRITTEN",
            confidence=95.0,
            model_version="TextLens v2.0",
            passages_count=1,
            details={"analysis_id": aid, "chunks": []}
        )

        export_mock = os.path.join(EXPORTS_FOLDER, f"TextLens_Report_{aid}_mock.pdf")
        with open(export_mock, "w") as f:
            f.write("mock pdf content")
        self.assertTrue(os.path.exists(export_mock))

        # Delete via AJAX
        del_resp = self.client.post(
            f"/history/delete/{aid}",
            headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"}
        )
        self.assertEqual(del_resp.status_code, 200)
        del_data = del_resp.get_json()
        self.assertTrue(del_data.get("success"))
        self.assertEqual(del_data.get("analysis_id"), aid)

        # Verify record is deleted
        self.assertIsNone(db.get_analysis_by_id(aid))
        # Verify export file is cleaned up
        self.assertFalse(os.path.exists(export_mock))

    def test_07_export_routes(self):
        """Verify /api/history/export-json, /api/export/<id>/markdown, /api/export/<id>/pdf"""
        records = db.get_all_analyses()
        self.assertTrue(len(records) > 0)
        aid = records[0]["analysis_id"]

        # Export JSON
        resp_json = self.client.get("/api/history/export-json")
        self.assertEqual(resp_json.status_code, 200)
        data = resp_json.get_json()
        self.assertIn("records", data)

        # Export Markdown
        resp_md = self.client.get(f"/api/export/{aid}/markdown")
        self.assertEqual(resp_md.status_code, 200)
        self.assertIn(b"TextLens Analysis Report", resp_md.data)

        # Export PDF
        resp_pdf = self.client.get(f"/api/export/{aid}/pdf")
        self.assertEqual(resp_pdf.status_code, 200)
        self.assertEqual(resp_pdf.content_type, "application/pdf")

    def test_08_model_performance_route(self):
        """Verify GET /model-performance"""
        resp = self.client.get("/model-performance")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Model Benchmarks", resp.data)

    def test_09_settings_route_get_post_and_zero_telemetry(self):
        """Verify GET and POST /settings with strictly zero hardware telemetry"""
        # GET Settings
        get_resp = self.client.get("/settings")
        self.assertEqual(get_resp.status_code, 200)
        self.assertIn(b"Settings &amp; Personalization", get_resp.data)

        # Strictly check for zero hardware telemetry
        hardware_terms = [b"RTX", b"GTX", b"GeForce", b"NVIDIA", b"CUDA", b"VRAM", b"CPU Core", b"Hardware &amp; Execution"]
        for term in hardware_terms:
            self.assertNotIn(term, get_resp.data)

        # POST Settings via JSON
        post_json = self.client.post(
            "/settings",
            json={"theme": "dark", "fontSize": "large", "density": "comfortable"},
            headers={"Accept": "application/json"}
        )
        self.assertEqual(post_json.status_code, 200)
        pdata = post_json.get_json()
        self.assertTrue(pdata.get("success"))
        self.assertEqual(pdata.get("message"), "Settings updated successfully.")

        # POST Settings via Form
        post_form = self.client.post(
            "/settings",
            data={"theme": "light", "fontSize": "standard"},
            follow_redirects=True
        )
        self.assertEqual(post_form.status_code, 200)
        self.assertIn(b"Settings updated successfully.", post_form.data)

    def test_10_help_route(self):
        """Verify GET /help"""
        resp = self.client.get("/help")
        self.assertEqual(resp.status_code, 200)
        self.assertIn(b"Help &amp; Documentation", resp.data)

    def test_11_api_analyze_text(self):
        """Verify POST /api/analyze-text"""
        payload = {"text": "In quantum electrodynamics, photon interactions are described through perturbation series."}
        resp = self.client.post("/api/analyze-text", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertIn("overall_prediction", data)
        self.assertIn("ai_percentage", data)
        self.assertIn("human_percentage", data)
        self.assertIn("confidence", data)
        self.assertIn("chunks", data)

    # -------------------------------------------------------------
    # 2. database.py contract verification
    # -------------------------------------------------------------

    def test_12_database_contract(self):
        """Verify delete_all_analyses(), delete_analysis(id), get_all_analyses(), get_stats(), and chunk queries."""
        # Clean start
        db.delete_all_analyses()
        stats0 = db.get_stats()
        self.assertEqual(stats0["total_analyses"], 0)

        # Insert test records
        aid1 = "test_aid_001"
        chunks1 = [
            {"chunk_id": 1, "text": "AI generated passage 1", "ai_probability": 0.95, "human_probability": 0.05, "classification": "AI-WRITTEN"},
            {"chunk_id": 2, "text": "Human written passage 2", "ai_probability": 0.10, "human_probability": 0.90, "classification": "HUMAN-WRITTEN"}
        ]
        db.save_analysis(
            analysis_id=aid1,
            input_type="text",
            document_name="Doc 1",
            word_count=40,
            char_count=200,
            ai_percentage=50.0,
            human_percentage=50.0,
            uncertain_percentage=0.0,
            overall_prediction="UNCERTAIN",
            confidence=50.0,
            model_version="TextLens v2.0",
            passages_count=2,
            details={"analysis_id": aid1, "chunks": chunks1}
        )

        aid2 = "test_aid_002"
        chunks2 = [
            {"chunk_id": 1, "text": "Another AI passage", "ai_probability": 0.88, "human_probability": 0.12, "classification": "AI-WRITTEN"}
        ]
        db.save_analysis(
            analysis_id=aid2,
            input_type="docx",
            document_name="Doc 2",
            word_count=25,
            char_count=150,
            ai_percentage=88.0,
            human_percentage=12.0,
            uncertain_percentage=0.0,
            overall_prediction="AI-WRITTEN",
            confidence=88.0,
            model_version="TextLens v2.0",
            passages_count=1,
            details={"analysis_id": aid2, "chunks": chunks2}
        )

        # Test get_all_analyses
        all_rec = db.get_all_analyses()
        self.assertEqual(len(all_rec), 2)

        # Test get_stats
        stats = db.get_stats()
        self.assertEqual(stats["total_analyses"], 2)
        self.assertEqual(stats["total_words"], 65)

        # Test Chunk Queries
        c_list = db.get_analysis_chunks(aid1)
        self.assertEqual(len(c_list), 2)

        c1 = db.get_chunk_by_id(aid1, 1)
        self.assertIsNotNone(c1)
        self.assertEqual(c1["chunk_id"], 1)

        c_ai = db.query_chunks(classification="AI-WRITTEN")
        self.assertEqual(len(c_ai), 2)

        c_prob = db.query_chunks(min_ai_prob=0.90)
        self.assertEqual(len(c_prob), 1)

        # Test delete_analysis by analysis_id
        del_ok = db.delete_analysis(aid1)
        self.assertTrue(del_ok)
        self.assertEqual(len(db.get_all_analyses()), 1)

        # Test delete_all_analyses
        count_del = db.delete_all_analyses()
        self.assertEqual(count_del, 1)
        self.assertEqual(len(db.get_all_analyses()), 0)

    # -------------------------------------------------------------
    # 3. document_processor.py verification
    # -------------------------------------------------------------

    def test_13_document_processor_strict_validation(self):
        """Verify strict validation and rejection message for unsupported and spoofed files."""
        expected_msg = "File format not supported. Please upload a PDF or DOCX file."

        # Unsupported extensions
        unsupported = ["test.txt", "test.xlsx", "test.pptx", "test.zip", "test.png", "test.jpg", "test.csv"]
        for fn in unsupported:
            valid, err = dp.validate_document(b"Sample file content", filename=fn)
            self.assertFalse(valid)
            self.assertEqual(err, expected_msg)

        # Spoofed PDF (extension .pdf but invalid header / text content)
        fake_pdf = b"This is plain text with no PDF magic bytes."
        valid_pdf, err_pdf = dp.validate_document(fake_pdf, filename="fake.pdf")
        self.assertFalse(valid_pdf)
        self.assertEqual(err_pdf, expected_msg)

        # Spoofed DOCX (extension .docx but generic non-word zip)
        fake_docx_buf = io.BytesIO()
        with zipfile.ZipFile(fake_docx_buf, 'w') as zf:
            zf.writestr("test.txt", "not openxml word document")
        fake_docx_bytes = fake_docx_buf.getvalue()

        valid_docx, err_docx = dp.validate_document(fake_docx_bytes, filename="fake.docx")
        self.assertFalse(valid_docx)
        self.assertEqual(err_docx, expected_msg)

        # Genuine PDF file path
        valid_real_pdf, err_real_pdf = dp.validate_document(self.valid_pdf_path)
        self.assertTrue(valid_real_pdf)
        self.assertIsNone(err_real_pdf)

        # Genuine DOCX file path
        valid_real_docx, err_real_docx = dp.validate_document(self.valid_docx_path)
        self.assertTrue(valid_real_docx)
        self.assertIsNone(err_real_docx)

    # -------------------------------------------------------------
    # 4. Clear History & Orphan File Cleanup
    # -------------------------------------------------------------

    def test_14_clear_history_orphan_cleanup(self):
        """Verify that Clear History deletes both SQLite records and all orphan export files."""
        # Insert a record
        self.client.post("/detector", data={"text": "Temporary analysis for clear history testing."})
        self.assertTrue(len(db.get_all_analyses()) > 0)

        # Plant orphan export files
        orphan1 = os.path.join(EXPORTS_FOLDER, "orphan_test_1.pdf")
        orphan2 = os.path.join(EXPORTS_FOLDER, "orphan_test_2.md")
        with open(orphan1, "w") as f:
            f.write("orphan pdf")
        with open(orphan2, "w") as f:
            f.write("orphan markdown")
        self.assertTrue(os.path.exists(orphan1))
        self.assertTrue(os.path.exists(orphan2))

        # Invoke POST /history/clear via AJAX
        resp = self.client.post(
            "/history/clear",
            headers={"X-Requested-With": "XMLHttpRequest", "Accept": "application/json"}
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.get_json()
        self.assertTrue(data.get("success"))

        # Verify SQLite table is completely empty
        self.assertEqual(len(db.get_all_analyses()), 0)

        # Verify orphan export files are completely removed
        self.assertFalse(os.path.exists(orphan1))
        self.assertFalse(os.path.exists(orphan2))

    # -------------------------------------------------------------
    # 5. Model Loading and Inference Stability
    # -------------------------------------------------------------

    def test_15_model_loading_and_inference(self):
        """Verify model loading and batched inference consistency."""
        ms = ModelService()
        info = ms.get_model_info()
        self.assertIn("active_model_name", info)
        self.assertEqual(info["active_model_name"], "TextLens Advanced Multi-Layer Ensemble (V3)")
        self.assertEqual(info["active_model_type"], "ensemble")
        self.assertTrue(info["has_ensemble"])
        self.assertEqual(info["num_features"], 74)
        self.assertIn("5 analytical layers", info["feature_dimension"])
        self.assertIn("vocab_size", info)

        passages = [
            "In recent years, artificial neural networks have advanced dramatically.",
            "I walked into the kitchen and made myself a cup of Earl Grey tea."
        ]
        results = ms.predict_batch_proba(passages)
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertIn("ai_probability", r)
            self.assertIn("human_probability", r)
            self.assertAlmostEqual(r["ai_probability"] + r["human_probability"], 1.0, places=1)

    def test_16_text_analyzer_evidence_sufficiency_and_uncertainty(self):
        """Verify TextAnalyzer evidence sufficiency guards and calibrated uncertainty thresholds."""
        from services.text_analyzer import TextAnalyzer
        analyzer = TextAnalyzer()
        self.assertEqual(analyzer.uncertainty_lower, 0.39)
        self.assertEqual(analyzer.uncertainty_upper, 0.78)

        # 3-way calibrated classification
        self.assertEqual(analyzer.classify_probability(0.30)[0], "HUMAN-WRITTEN")
        self.assertEqual(analyzer.classify_probability(0.85)[0], "AI-WRITTEN")
        self.assertEqual(analyzer.classify_probability(0.55)[0], "UNCERTAIN")

        # Evidence sufficiency: short text (<25 words or <150 chars)
        short_text = "This text is far too short to evaluate."
        suff = analyzer.check_evidence_sufficiency(short_text)
        self.assertFalse(suff["sufficient_evidence"])
        self.assertIn("warning", suff)

        # Chunks and aggregation on short text
        chunks = analyzer.chunk_text(short_text)
        for c in chunks:
            c["ai_probability"] = 0.95
            c["classification"] = "AI-WRITTEN"
        res = analyzer.aggregate_analysis(chunks)
        self.assertTrue(res["insufficient_evidence"])
        self.assertEqual(res["overall_prediction"], "UNCERTAIN")
        self.assertEqual(res["confidence"], 50.0)
        self.assertIsNotNone(res["warning"])

    def test_17_text_analyzer_non_overlapping_word_aggregation(self):
        """Verify that multi-chunk text with sentence overlap prevents word double-counting."""
        from services.text_analyzer import TextAnalyzer
        analyzer = TextAnalyzer(target_chunk_words=30, min_chunk_words=10, overlap_sentences=1)
        long_text = (
            "Sentence one discusses advanced natural language models and artificial intelligence research in depth. "
            "Sentence two explains how transformer architectures utilize multi-head self-attention mechanisms efficiently. "
            "Sentence three explores gradient descent optimization strategies across high-dimensional parameter spaces. "
            "Sentence four concludes that careful empirical calibration is essential for responsible model deployment."
        )
        original_words = len(long_text.split())
        chunks = analyzer.chunk_text(long_text)
        self.assertGreater(len(chunks), 1)

        # Check unique word counts sum up to original words
        unique_sum = sum(c["unique_word_count"] for c in chunks)
        self.assertEqual(unique_sum, original_words)

        for c in chunks:
            c["ai_probability"] = 0.85
            c["classification"] = "AI-WRITTEN"
        res = analyzer.aggregate_analysis(chunks)
        self.assertEqual(res["total_words"], original_words)
        self.assertEqual(res["overall_prediction"], "AI-WRITTEN")


if __name__ == "__main__":
    unittest.main()
