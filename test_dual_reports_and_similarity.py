"""
Comprehensive Test Suite for TextLens Dual Institutional Reports & Similarity Detection Engine.
Verifies DrillBit-style AI Content Detection Report, Similarity Report, local corpus matching,
exclusions, block-level consistency, PDF generators, database schema, and Flask endpoints.
"""

import os
import io
import json
import unittest
import tempfile
import shutil
import pymupdf
import docx

from app import app
import database.db as db
from services.model_service import ModelService
from services.text_analyzer import TextAnalyzer
from services.similarity_engine import SimilarityEngine
from services.ai_report_generator import AIReportGenerator
from services.similarity_report_generator import SimilarityReportGenerator


class TestSimilarityEngine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = SimilarityEngine()

    def test_corpus_loaded(self):
        """Verifies local corpus documents are indexed."""
        self.assertGreater(len(self.engine.corpus), 0)
        first_doc = self.engine.corpus[0]
        self.assertIn("source_id", first_doc)
        self.assertIn("title", first_doc)
        self.assertIn("norm_words", first_doc)

    def test_normalization_and_tokenization(self):
        """Checks token normalization, case folding, and span extraction."""
        text = "Hello, World! This is an AI-Text-Detector test."
        words, spans = self.engine.tokenize_with_spans(text)
        self.assertEqual(len(words), len(spans))
        self.assertEqual(self.engine.normalize_token("Hello,"), "hello")
        self.assertEqual(self.engine.normalize_token("AI-Text-Detector"), "aitextdetector")

    def test_quotation_and_bibliography_exclusions(self):
        """Verifies quotes and reference sections are identified for exclusion."""
        doc = (
            "This is introduction.\n\n"
            "\"This is a quoted string that should be excluded from similarity check because it is in quotes.\"\n\n"
            "References\n"
            "[1] Author et al., 2026. Academic Paper.\n"
        )
        quotes = self.engine.find_quotations(doc)
        self.assertGreater(len(quotes), 0)

        bib = self.engine.find_bibliography_span(doc)
        self.assertIsNotNone(bib)
        self.assertGreater(bib[1], bib[0])

    def test_similarity_calculation_match(self):
        """Verifies exact and shingled match against indexed corpus document."""
        # This matches mpii_gaze_2018 in the corpus
        sample_query = (
            "This work presents the MPIIGaze dataset, and explores how appearance-based gaze "
            "estimation can be performed in natural conditions. The work considers the challenges "
            "of estimating gaze with natural head movements and varying illumination; head pose and eye appearance. "
            "Images were taken during normal laptop usage to create this dataset, and the gaze was estimated "
            "using a convolutional neural network."
        )
        res = self.engine.calculate_similarity(sample_query)
        self.assertGreater(res["similarity_percentage"], 50.0)
        self.assertGreater(res["matched_sources_count"], 0)
        self.assertEqual(res["sources"][0]["location_id"], 1)
        self.assertIn("color", res["sources"][0])

    def test_similarity_calculation_original_doc(self):
        """Verifies a completely novel document has 0% similarity."""
        novel_text = (
            "Zebras and penguins decided to build an espresso machine on the rings of Saturn "
            "using quantum origami and purple marshmallow lasers that sang Beethoven symphonies."
        )
        res = self.engine.calculate_similarity(novel_text)
        self.assertEqual(res["similarity_percentage"], 0.0)
        self.assertEqual(res["matched_sources_count"], 0)
        self.assertEqual(res["grade"], "A")


class TestSentenceAndBlockLevelAI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = TextAnalyzer()
        cls.model_service = ModelService()

    def test_analyze_document_blocks_and_sentences(self):
        """Verifies sentence and block level analysis with mathematical consistency."""
        doc_data = {
            "file_type": "text",
            "text": (
                "Deep learning models have transformed natural language generation in unexpected ways. "
                "Syntactic predictability and low token perplexity frequently characterize synthetic writing. "
                "Researchers evaluate multiple analytical features across stylometric distributions.\n\n"
                "The quick brown fox jumps over the lazy sleeping dog every single morning. "
                "The sun rises in the east and sets in the west with reliable astronomical rhythm."
            )
        }
        res = self.analyzer.analyze_document_blocks_and_sentences(
            doc_data,
            model_service=self.model_service,
            ai_sentence_threshold=0.55
        )

        self.assertIn("ai_percentage", res)
        self.assertIn("human_percentage", res)
        self.assertAlmostEqual(res["ai_percentage"] + res["human_percentage"] + res["excluded_percentage"], 100.0, places=1)
        self.assertGreater(len(res["sentences"]), 0)

        # Every sentence must have required fields
        for s in res["sentences"]:
            self.assertIn("sentence_id", s)
            self.assertIn("is_flagged", s)
            self.assertIn("ai_probability", s)
            self.assertIn("word_count", s)


class TestDualReportPDFGenerators(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(prefix="textlens_report_tests_")
        self.out_dir = os.path.join(self.temp_dir.name, "exports")
        os.makedirs(self.out_dir, exist_ok=True)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_ai_report_generator_pdf(self):
        """Verifies AI Content Detection Report PDF creation and layout validity."""
        ai_data = {
            "ai_percentage": 18.5,
            "human_percentage": 81.5,
            "excluded_percentage": 0.0,
            "total_words": 1500,
            "total_sentences": 45,
            "total_pages": 4,
            "ai_matched_words": 277,
            "total_blocks": 2,
            "included_blocks": 2,
            "excluded_blocks": 0,
            "flagged_blocks": [
                {"block_id": 1, "sentences_count": 10, "words_count": 180, "ai_matched_percentage": 12.0, "status": "INCLUDED"},
                {"block_id": 2, "sentences_count": 8, "words_count": 97, "ai_matched_percentage": 6.5, "status": "INCLUDED"}
            ],
            "sentences": [
                {"sentence_id": 1, "block_id": 1, "paragraph_idx": 1, "text": "This is a flagged sentence.", "is_flagged": True},
                {"sentence_id": 2, "block_id": None, "paragraph_idx": 2, "text": "This is a clean human sentence.", "is_flagged": False}
            ],
            "methodology": {
                "content": "Multi-layer analysis.",
                "why_scores_vary": "Scoring differences.",
                "how_to_use": "Reviewer evidence."
            }
        }
        meta = {
            "analysis_id": "test_ai_001",
            "display_id": "8841920",
            "filename": "Research_Report.pdf",
            "author": "TEST AUTHOR",
            "submitted_by": "test@domain.edu",
            "submission_date": "2026-11-29 12:00:00",
            "document_type": "Project Work",
            "language": "English",
            "total_pages": 4
        }
        out_path = os.path.join(self.out_dir, "Test_AI_Report.pdf")
        res_path = AIReportGenerator.generate_pdf(ai_data, meta, out_path)
        self.assertTrue(os.path.exists(res_path))

        # Inspect with PyMuPDF
        doc = pymupdf.open(res_path)
        self.assertGreaterEqual(len(doc), 3) # Page 1 Overview, Page 2 Blocks, Page 3 Doc text
        doc.close()

    def test_similarity_report_generator_pdf(self):
        """Verifies Similarity Report PDF creation and layout validity."""
        sim_data = {
            "similarity_percentage": 4.0,
            "matched_words": 60,
            "total_words": 1500,
            "grade": "A",
            "matched_sources_count": 1,
            "sources": [
                {
                    "location_id": 1,
                    "source_title": "Academic Reference Work 2024",
                    "source_domain": "ieee.org/sample",
                    "source_type": "Publication",
                    "percentage": 4.0,
                    "color": {"badge_bg": "#EC4899", "highlight_bg": "#FCE7F3"}
                }
            ],
            "matched_passages": [
                {
                    "location_id": 1,
                    "matched_text": "This is matching passage from the academic reference work.",
                    "word_count": 10,
                    "color": {"badge_bg": "#EC4899", "highlight_bg": "#FCE7F3"}
                }
            ],
            "content_composition": {
                "matched_percentage": 4.0,
                "unmatched_percentage": 93.0,
                "excluded_percentage": 3.0,
                "words_lt_14_percentage": 2.0,
                "quotes_percentage": 1.0
            },
            "source_types": [{"type": "Publication", "percentage": 4.0}],
            "exclusions_applied": {"quotes": "Excluded", "references": "Excluded", "words_less_than_14": "Excluded"},
            "database_selection": {"language": "English", "student_papers": "Yes", "journals_publishers": "Yes", "internet_web": "Yes", "institutional_repository": "Yes"}
        }
        meta = {
            "analysis_id": "test_sim_001",
            "display_id": "8841920",
            "filename": "Research_Report.pdf",
            "author": "TEST AUTHOR",
            "submitted_by": "test@domain.edu",
            "submission_date": "2026-11-29 12:00:00",
            "document_type": "Project Work",
            "language": "English",
            "total_pages": 4,
            "raw_blocks": [{"text": "This is matching passage from the academic reference work."}]
        }
        out_path = os.path.join(self.out_dir, "Test_Similarity_Report.pdf")
        res_path = SimilarityReportGenerator.generate_pdf(sim_data, meta, out_path)
        self.assertTrue(os.path.exists(res_path))

        doc = pymupdf.open(res_path)
        self.assertGreaterEqual(len(doc), 3)
        doc.close()


class TestFlaskEndpointsAndIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        app.config["TESTING"] = True
        cls.client = app.test_client()

    def test_document_analyzer_page_get(self):
        """Checks Document Analyzer GET request loads correctly."""
        res = self.client.get("/document-analyzer")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Document Analysis", res.data)
        self.assertIn(b"Similarity Options", res.data)

    def test_document_analyzer_pdf_upload_and_dual_reports(self):
        """Simulates PDF upload and verifies dual report calculation and endpoints."""
        # Create a small valid PDF in memory without personal placeholder defaults
        pdf_doc = pymupdf.open()
        p = pdf_doc.new_page()
        test_content = (
            "People with severe motor impairment, such as those with amyotrophic lateral sclerosis (ALS), "
            "quadriplegia, brainstem stroke or locked-in syndrome, often cannot speak, press switches or use "
            "their hands, yet they still need to ask for food, water, medicine and urgent help. Commercial "
            "augmentative and alternative communication (AAC) devices using infrared eye-tracking bars cost "
            "between $5,000 and $18,000.\n\n"
            "This project presents an eye-gaze and head-movement communication system that works with an ordinary webcam. "
            "Unique unmatched concluding discussion authored specifically for integration verification."
        )
        p.insert_textbox(pymupdf.Rect(50, 50, 545, 780), test_content, fontsize=11)
        pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()

        data = {
            "file": (io.BytesIO(pdf_bytes), "test_patient_report.pdf"),
            "author": "",
            "exclude_quotes": "1",
            "exclude_references": "1",
            "exclude_words_14": "1"
        }

        res = self.client.post(
            "/document-analyzer",
            data=data,
            content_type="multipart/form-data"
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"AI Content Detection Report", res.data)
        self.assertIn(b"Similarity Report", res.data)
        self.assertIn(b"In-Document Forensic Preview", res.data)
        # Verify full document inline similarity rendering (both matched & unmatched segments)
        self.assertIn(b"sim-inline-match", res.data)
        self.assertIn(b"Unique unmatched concluding discussion", res.data)

        # Retrieve saved record from SQLite
        all_recs = db.get_all_analyses(limit=1)
        self.assertGreater(len(all_recs), 0)
        latest = all_recs[0]
        self.assertEqual(latest["document_name"], "test_patient_report.pdf")
        self.assertIn("similarity_percentage", latest)
        self.assertIn("similarity_grade", latest)

        a_id = latest["analysis_id"]

        # Test View AI Report
        res_ai = self.client.get(f"/report/{a_id}/ai")
        self.assertEqual(res_ai.status_code, 200)
        self.assertIn(b"AI Content Detection Report", res_ai.data)
        self.assertIn(b"Not specified", res_ai.data)
        self.assertNotIn(b"northcampuslibrary", res_ai.data)
        self.assertNotIn(b"Submitter Account", res_ai.data)
        self.assertNotIn(b"98.4%", res_ai.data)
        self.assertNotIn(b"Ledger Hash", res_ai.data)

        # Test View Similarity Report
        res_sim = self.client.get(f"/report/{a_id}/similarity")
        self.assertEqual(res_sim.status_code, 200)
        self.assertIn(b"Corpus Overlap &amp; Attribution Analysis", res_sim.data)
        self.assertIn(b"sim-inline-match", res_sim.data)
        self.assertIn(b"Unique unmatched concluding discussion", res_sim.data)
        self.assertNotIn(b"Grade B: Upgrade", res_sim.data)

        # Test Download AI PDF & verify contents + logo dimensions
        res_ai_pdf = self.client.get(f"/api/export/{a_id}/ai-pdf")
        self.assertEqual(res_ai_pdf.status_code, 200)
        self.assertEqual(res_ai_pdf.content_type, "application/pdf")
        ai_doc = pymupdf.open(stream=res_ai_pdf.data, filetype="pdf")
        self.assertGreaterEqual(len(ai_doc), 5)
        ai_pdf_text = "\n".join(pg.get_text() for pg in ai_doc)
        self.assertNotIn("northcampuslibrary", ai_pdf_text.lower())
        self.assertNotIn("submitter account", ai_pdf_text.lower())
        self.assertNotIn("98.4%", ai_pdf_text)
        self.assertNotIn("cryptographic", ai_pdf_text.lower())
        self.assertNotIn("punithurs", ai_pdf_text.lower())
        ai_doc.close()

        # Test Download Similarity PDF & verify full inline highlight text + no fabricated split
        res_sim_pdf = self.client.get(f"/api/export/{a_id}/similarity-pdf")
        self.assertEqual(res_sim_pdf.status_code, 200)
        self.assertEqual(res_sim_pdf.content_type, "application/pdf")
        sim_doc = pymupdf.open(stream=res_sim_pdf.data, filetype="pdf")
        self.assertGreaterEqual(len(sim_doc), 4)
        sim_pdf_text = "\n".join(pg.get_text() for pg in sim_doc)
        self.assertIn("Unique unmatched concluding discussion", sim_pdf_text)
        self.assertNotIn("cryptographically", sim_pdf_text.lower())
        self.assertNotIn("b: upgrade", sim_pdf_text.lower())
        self.assertNotIn("punithurs", sim_pdf_text.lower())
        sim_doc.close()

    def test_embedded_author_metadata_and_brand_integrity(self):
        """Verifies real embedded author extraction, transparent logo assets, and absence of misleading claims."""
        from PIL import Image

        # 1. Logo & Favicon integrity checks
        logo_path = os.path.join(app.root_path, "static", "images", "textlens-logo.png")
        fav_path = os.path.join(app.root_path, "static", "images", "favicon.png")
        self.assertTrue(os.path.exists(logo_path))
        self.assertTrue(os.path.exists(fav_path))
        with Image.open(logo_path) as im:
            self.assertEqual(im.size, (601, 353))
            self.assertEqual(im.mode, "RGBA")
        with Image.open(fav_path) as fv:
            self.assertEqual(fv.size, (128, 128))
        for removed_dup in ["logo.png", "textlens-logo.jpg", "favicon-32.png", "favicon-64.png"]:
            self.assertFalse(os.path.exists(os.path.join(app.root_path, "static", "images", removed_dup)))

        # 2. Check navbar doesn't duplicate TextLens text beside logo and no misleading copy exists across routes
        forbidden = [
            "northcampuslibrary@nie.ac.in", "submitter account", "cryptographic report verification",
            "ledger hash", "verified audit", "100% on-device", "100% local", "100% offline",
            "zero telemetry", "zero external api", "20,218,437", "drillbit", "b-upgrade", "98.4%"
        ]
        for route in ["/", "/dashboard", "/detector", "/document-analyzer", "/history", "/model-performance", "/settings", "/help"]:
            resp = self.client.get(route)
            self.assertEqual(resp.status_code, 200)
            body_low = resp.data.decode("utf-8").lower()
            self.assertNotIn('<span class="brand-title">textlens</span>', body_low)
            for term in forbidden:
                self.assertNotIn(term, body_low, f"Found '{term}' unexpectedly on {route}")

        # 3. Embedded PDF author metadata extracted cleanly when form author is omitted
        pdf_doc = pymupdf.open()
        pdf_doc.set_metadata({"author": "Dr. Elena Vance", "title": "Embedded Title"})
        page = pdf_doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 545, 780), "Independent evaluation paragraph written to verify authentic PDF metadata extraction across pipelines cleanly.", fontsize=11)
        pdf_bytes = pdf_doc.tobytes()
        pdf_doc.close()

        res = self.client.post(
            "/document-analyzer",
            data={"file": (io.BytesIO(pdf_bytes), "authored_doc.pdf")},
            content_type="multipart/form-data"
        )
        self.assertEqual(res.status_code, 200)
        latest = db.get_all_analyses(limit=1)[0]
        self.assertEqual(latest["document_name"], "authored_doc.pdf")
        a_id = latest["analysis_id"]
        ai_html = self.client.get(f"/report/{a_id}/ai").data.decode("utf-8")
        self.assertIn("Dr. Elena Vance", ai_html)
        sim_html = self.client.get(f"/report/{a_id}/similarity").data.decode("utf-8")
        self.assertIn("Dr. Elena Vance", sim_html)


if __name__ == "__main__":
    unittest.main()
