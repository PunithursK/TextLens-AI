"""
TextLens — Core Flask Application.
Provides dashboard, text analysis, multi-page PDF & DOCX document analysis,
passage chunking, word-weighted aggregation, SQLite history, and dual PDF/Markdown report export.
"""

import os
import uuid
import json
import zipfile
import io
import pymupdf
from datetime import datetime
from flask import (
    Flask, render_template, request, jsonify, redirect, url_for,
    send_file, flash
)
from werkzeug.utils import secure_filename

# Services & Database
from services.model_service import ModelService
from services.text_analyzer import TextAnalyzer
from services.document_extractor import DocumentExtractor
from services.markdown_converter import MarkdownConverter
from services.report_generator import ReportGenerator
from services.similarity_engine import SimilarityEngine
from services.ai_report_generator import AIReportGenerator
from services.similarity_report_generator import SimilarityReportGenerator
import database.db as db
from document_processor import validate_document, REJECTION_ERROR_MESSAGE, DocumentProcessor

import warnings
warnings.filterwarnings("ignore")

# Configure logging: suppress console logs for clean terminal output and route to app.log
import logging
logging.basicConfig(filename="app.log", level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logging.getLogger('werkzeug').setLevel(logging.ERROR)
logging.getLogger('ModelService').setLevel(logging.INFO)

# Suppress Flask CLI banner
import flask.cli
flask.cli.show_server_banner = lambda *args: None

app = Flask(__name__)
app.secret_key = os.urandom(24)

# Uploads and temporary files
UPLOAD_FOLDER = os.environ.get(
    "TEXTLENS_UPLOAD_DIR",
    os.path.join(os.path.dirname(__file__), "uploads"),
)
EXPORTS_FOLDER = os.environ.get(
    "TEXTLENS_EXPORT_DIR",
    os.path.join(UPLOAD_FOLDER, "exports"),
)
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(EXPORTS_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 35 * 1024 * 1024  # 35 MB limit
ALLOWED_EXTENSIONS = {"pdf", "docx"}

# Initialize Services
db.init_db()
model_service = ModelService()
text_analyzer = TextAnalyzer()
similarity_engine = SimilarityEngine()
doc_extractor = DocumentExtractor(upload_folder=UPLOAD_FOLDER)
doc_processor = DocumentProcessor(upload_folder=UPLOAD_FOLDER)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _clean_doc_metadata(raw_meta: dict, record: dict = None, analysis_id: str = None) -> dict:
    """Normalizes document metadata and strips legacy submitter/personal placeholder fields."""
    meta = dict(raw_meta or {})
    meta.pop("submitted_by", None)
    aid = analysis_id or meta.get("analysis_id") or (record or {}).get("analysis_id", "")
    author = (meta.get("author") or "").strip() or None
    meta["author"] = author
    meta.setdefault("analysis_id", aid)
    meta.setdefault("display_id", "".join(str(ord(c) % 10) for c in aid)[:7] or "0000000")
    meta.setdefault("filename", (record or {}).get("document_name", "Uploaded Document"))
    meta.setdefault("submission_date", (record or {}).get("created_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
    meta.setdefault("document_type", "Document")
    meta.setdefault("language", "English")
    meta.setdefault("total_pages", 1)
    return meta


def _ensure_similarity_annotations(sim_data: dict, doc_metadata: dict) -> dict:
    """Ensures similarity_data contains annotated_paragraphs built from full original text."""
    if not isinstance(sim_data, dict):
        return sim_data
    sim_copy = dict(sim_data)
    if not sim_copy.get("annotated_paragraphs"):
        full_text = doc_metadata.get("full_text", "")
        if not full_text and doc_metadata.get("raw_blocks"):
            full_text = "\n\n".join(
                b.get("text", "").strip() for b in doc_metadata.get("raw_blocks", []) if b.get("text", "").strip()
            )
        if full_text:
            sim_copy["annotated_paragraphs"] = SimilarityEngine.build_annotated_paragraphs(
                full_text,
                sim_copy.get("matched_passages", []),
                sim_copy.get("excluded_spans", []),
            )
    return sim_copy


# -------------------------------------------------------------
# Web Routes
# -------------------------------------------------------------

@app.route("/")
def home():
    """Landing homepage with hero, metrics ticker, feature grid, how it works, and footer."""
    stats = db.get_dashboard_statistics()
    model_info = model_service.get_model_info()
    return render_template(
        "home.html",
        active_page="home",
        stats=stats,
        model_info=model_info
    )


@app.route("/dashboard")
def dashboard():
    """Dashboard displaying high-level stats, recent analyses, model & dataset info."""
    stats = db.get_dashboard_statistics()
    recent_analyses = db.get_all_analyses(limit=6)
    model_info = model_service.get_model_info()

    # Load dataset summary if present
    dataset_summary = {}
    summary_path = os.path.join(os.path.dirname(__file__), "dataset", "reports", "dataset_summary.json")
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as f:
                dataset_summary = json.load(f)
        except Exception:
            dataset_summary = {}

    return render_template(
        "dashboard.html",
        active_page="dashboard",
        stats=stats,
        recent_analyses=recent_analyses,
        model_info=model_info,
        dataset_summary=dataset_summary
    )


@app.route("/detector", methods=["GET", "POST"])
def detector():
    """Text Detector page for direct text input and passage breakdown."""
    result = None
    input_text = ""

    if request.method == "POST":
        input_text = request.form.get("text", "").strip()
        if input_text:
            analysis_id = f"txt_{uuid.uuid4().hex[:10]}"
            chunks = text_analyzer.chunk_text(input_text, source_ref="Input Text")
            
            if not chunks:
                chunks = [{
                    "chunk_id": 1,
                    "text": input_text,
                    "word_count": len(input_text.split()),
                    "char_count": len(input_text),
                    "source_ref": "Input Text",
                    "page_num": None
                }]

            # Batched inference
            chunk_texts = [c["text"] for c in chunks]
            probs = model_service.predict_batch_proba(chunk_texts)

            for c, p in zip(chunks, probs):
                c["ai_probability"] = p["ai_probability"]
                c["human_probability"] = p["human_probability"]
                cat, is_uncertain = text_analyzer.classify_probability(p["ai_probability"])
                c["classification"] = cat
                c["is_uncertain"] = is_uncertain
                c["confidence"] = round(max(p["ai_probability"], p["human_probability"]) * 100, 1)

            result = text_analyzer.aggregate_analysis(
                chunks,
                doc_metadata={
                    "analysis_id": analysis_id,
                    "filename": "Direct Text Input",
                    "input_type": "text",
                    "model_version": model_service.get_model_info().get("active_model_name")
                }
            )

            # Save in SQLite
            db.save_analysis(
                analysis_id=analysis_id,
                input_type="text",
                document_name="Direct Text Input",
                word_count=result["total_words"],
                char_count=result["total_chars"],
                ai_percentage=result["ai_percentage"],
                human_percentage=result["human_percentage"],
                uncertain_percentage=result["uncertain_percentage"],
                overall_prediction=result["overall_prediction"],
                confidence=result["confidence"],
                model_version=model_service.get_model_info().get("active_model_name", "TextLens v2.0"),
                passages_count=result["total_passages"],
                details=result
            )

    return render_template(
        "detector.html",
        active_page="detector",
        result=result,
        input_text=input_text
    )


@app.route("/document-analyzer", methods=["GET", "POST"])
def document_analyzer():
    """Document Analyzer for PDF and DOCX files with extraction preview and analysis."""
    result = None
    extraction = None
    markdown_preview = ""
    UNSUPPORTED_ERROR = REJECTION_ERROR_MESSAGE

    if request.method == "POST":
        if "file" not in request.files:
            flash("No file part uploaded", "danger")
            return redirect(request.url)

        file = request.files["file"]
        if file.filename == "":
            flash("No file selected", "warning")
            return redirect(request.url)

        # 1. Filename & Extension validation (Strictly PDF and DOCX only)
        if not file or not allowed_file(file.filename):
            flash(UNSUPPORTED_ERROR, "danger")
            return redirect(url_for("document_analyzer"))

        # 2. In-memory magic byte / file header verification
        header = file.read(2048)
        file.seek(0)

        orig_filename = secure_filename(file.filename) or "document"
        ext = orig_filename.rsplit(".", 1)[1].lower() if "." in orig_filename else ""

        is_valid_format = False
        if ext == "pdf":
            # PDF header check (%PDF-)
            if b"%PDF-" in header[:1024]:
                is_valid_format = True
        elif ext == "docx":
            # DOCX header check (ZIP PK\x03\x04)
            if header.startswith(b"PK\x03\x04"):
                is_valid_format = True

        if not is_valid_format:
            flash(UNSUPPORTED_ERROR, "danger")
            return redirect(url_for("document_analyzer"))

        file_id = uuid.uuid4().hex[:10]
        saved_filename = f"{file_id}_{orig_filename}"
        saved_path = os.path.join(app.config["UPLOAD_FOLDER"], saved_filename)

        try:
            file.save(saved_path)

            # 3. Deep structure verification before extraction
            is_deep_valid, _ = validate_document(saved_path, filename=orig_filename)
            if not is_deep_valid:
                if os.path.exists(saved_path):
                    os.remove(saved_path)
                flash(UNSUPPORTED_ERROR, "danger")
                return redirect(url_for("document_analyzer"))

            # 4. Extraction
            extraction = doc_extractor.extract_document(saved_path)
            if not extraction.get("success"):
                flash(f"Extraction failed: {extraction.get('error')}", "danger")
                return render_template("document_analyzer.html", active_page="document_analyzer")

            # 5. Markdown Conversion
            markdown_preview = MarkdownConverter.to_markdown(extraction)

            # 6. Intelligent Chunking
            chunks = text_analyzer.chunk_extracted_document(extraction)

            # 7. Predict Passages
            if chunks:
                chunk_texts = [c["text"] for c in chunks]
                probs = model_service.predict_batch_proba(chunk_texts)

                for c, p in zip(chunks, probs):
                    c["ai_probability"] = p["ai_probability"]
                    c["human_probability"] = p["human_probability"]
                    cat, is_uncertain = text_analyzer.classify_probability(p["ai_probability"])
                    c["classification"] = cat
                    c["is_uncertain"] = is_uncertain
                    c["confidence"] = round(max(p["ai_probability"], p["human_probability"]) * 100, 1)

            analysis_id = f"doc_{file_id}"
            # Numeric display ID (7 digits) for clean report indexing
            display_id = "".join(str(ord(c) % 10) for c in file_id)[:7]

            # Deep sentence-level and logical block-level AI detection
            ai_deep_result = text_analyzer.analyze_document_blocks_and_sentences(
                extraction,
                model_service=model_service,
                ai_sentence_threshold=0.55
            )

            # Similarity Detection against Local Indexed Corpus
            if ext == "pdf":
                full_text = "\n\n".join(p.get("text", "") for p in extraction.get("pages", []))
            elif ext == "docx":
                full_text = "\n\n".join(p.get("text", "") for p in extraction.get("paragraphs", []))
            else:
                full_text = extraction.get("text", "")

            exclude_quotes = request.form.get("exclude_quotes", "1") in ("1", "on", "true")
            exclude_references = request.form.get("exclude_references", "1") in ("1", "on", "true")
            exclude_words_14 = request.form.get("exclude_words_14", "1") in ("1", "on", "true")

            sim_options = {
                "exclude_quotes": exclude_quotes,
                "exclude_references": exclude_references,
                "min_words": 14 if exclude_words_14 else 6
            }
            similarity_result = similarity_engine.calculate_similarity(full_text, sim_options)

            # Authentic metadata only: form input -> embedded file metadata -> None
            author_name = request.form.get("author", "").strip() or extraction.get("author") or None
            submission_date_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            doc_meta = {
                "analysis_id": analysis_id,
                "display_id": display_id,
                "filename": orig_filename,
                "document_title": extraction.get("title") or orig_filename,
                "file_type": ext,
                "author": author_name,
                "submission_date": submission_date_str,
                "document_type": "PDF Document" if ext == "pdf" else "DOCX Document",
                "language": "English",
                "total_pages": extraction.get("total_pages", extraction.get("total_paragraphs", 0)),
                "warnings": extraction.get("warnings", []),
                "model_version": model_service.get_model_info().get("active_model_name", "TextLens Ensemble (V3)"),
                "full_text": full_text,
                "raw_blocks": ai_deep_result.get("raw_blocks", [])
            }

            result = text_analyzer.aggregate_analysis(chunks, doc_metadata=doc_meta)
            result["markdown_preview"] = markdown_preview
            result["warnings"] = extraction.get("warnings", [])
            result["ai_analysis"] = ai_deep_result
            result["similarity_analysis"] = similarity_result

            # Generate Dual Institutional PDF Reports
            ai_pdf_filename = f"AI_Content_Detection_Report_{display_id}.pdf"
            ai_pdf_path = os.path.join(EXPORTS_FOLDER, ai_pdf_filename)
            try:
                AIReportGenerator.generate_pdf(ai_deep_result, doc_meta, ai_pdf_path)
            except Exception as e:
                logging.error(f"Error generating AI PDF: {e}")
                ai_pdf_path = None

            sim_pdf_filename = f"Similarity_Report_{display_id}.pdf"
            sim_pdf_path = os.path.join(EXPORTS_FOLDER, sim_pdf_filename)
            try:
                SimilarityReportGenerator.generate_pdf(similarity_result, doc_meta, sim_pdf_path)
            except Exception as e:
                logging.error(f"Error generating Similarity PDF: {e}")
                sim_pdf_path = None

            full_details = {
                **result,
                "ai_analysis": ai_deep_result,
                "similarity_analysis": similarity_result,
                "doc_metadata": doc_meta,
                "ai_pdf_filename": ai_pdf_filename,
                "similarity_pdf_filename": sim_pdf_filename
            }

            # Save in SQLite with dual AI and similarity metrics
            db.save_analysis(
                analysis_id=analysis_id,
                input_type=ext,
                document_name=orig_filename,
                word_count=result["total_words"],
                char_count=result["total_chars"],
                ai_percentage=ai_deep_result["ai_percentage"],
                human_percentage=ai_deep_result["human_percentage"],
                uncertain_percentage=result["uncertain_percentage"],
                overall_prediction=result["overall_prediction"],
                confidence=result["confidence"],
                model_version=model_service.get_model_info().get("active_model_name", "TextLens v2.0"),
                passages_count=result["total_passages"],
                details=full_details,
                similarity_percentage=similarity_result["similarity_percentage"],
                similarity_grade=similarity_result["grade"],
                matched_sources_count=similarity_result["matched_sources_count"],
                excluded_percentage=ai_deep_result.get("excluded_percentage", 0.0),
                ai_report_path=ai_pdf_path,
                similarity_report_path=sim_pdf_path
            )

        except Exception as e:
            flash(f"Error analyzing document: {str(e)}", "danger")
        finally:
            # Clean up uploaded file from uploads folder to prevent accumulation
            if os.path.exists(saved_path):
                try:
                    os.remove(saved_path)
                except Exception:
                    pass

    ai_res = result.get("ai_analysis") if result else None
    sim_res = result.get("similarity_analysis") if result else None
    doc_meta = _clean_doc_metadata(result.get("doc_metadata"), analysis_id=(result or {}).get("analysis_id")) if result else None

    return render_template(
        "document_analyzer.html",
        active_page="document_analyzer",
        result=result,
        ai_result=ai_res,
        similarity_result=sim_res,
        doc_metadata=doc_meta,
        extraction=extraction,
        markdown_preview=markdown_preview
    )


@app.route("/history")
def history():
    """Historical records view."""
    records = db.get_all_analyses(limit=100)
    return render_template("history.html", active_page="history", records=records)


@app.route("/history/view/<analysis_id>")
def view_history_item(analysis_id):
    """View saved analysis details."""
    record = db.get_analysis_by_id(analysis_id)
    if not record:
        flash("Record not found.", "warning")
        return redirect(url_for("history"))

    details = dict(record.get("details") or {})
    if details.get("doc_metadata"):
        details["doc_metadata"] = _clean_doc_metadata(details.get("doc_metadata"), record=record, analysis_id=analysis_id)
    return render_template("history_view.html", active_page="history", record=record, details=details)


@app.route("/history/delete/<analysis_id>", methods=["POST"])
def delete_history_item(analysis_id):
    """Deletes a single analysis record."""
    try:
        success = db.delete_analysis(analysis_id)
        if success:
            msg = "Analysis record deleted successfully."
            # Also clean up any export files associated with this analysis_id
            try:
                for fn in os.listdir(EXPORTS_FOLDER):
                    if analysis_id in fn:
                        fp = os.path.join(EXPORTS_FOLDER, fn)
                        if os.path.isfile(fp):
                            os.remove(fp)
            except Exception:
                pass
            
            if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" or "application/json" in request.headers.get("Accept", ""):
                return jsonify({"success": True, "message": msg, "analysis_id": analysis_id}), 200
            flash(msg, "success")
        else:
            msg = "Could not delete record."
            if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" or "application/json" in request.headers.get("Accept", ""):
                return jsonify({"success": False, "message": msg}), 404
            flash(msg, "danger")
    except Exception as e:
        msg = f"Error deleting analysis: {str(e)}"
        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" or "application/json" in request.headers.get("Accept", ""):
            return jsonify({"success": False, "message": msg}), 500
        flash(msg, "danger")

    return redirect(url_for("history"))


@app.route("/history/clear", methods=["POST"])
@app.route("/api/history/clear", methods=["POST"])
def clear_all_history():
    """Clears all history records and associated export files safely."""
    try:
        count = db.delete_all_analyses()
        # Clean up temporary export files only
        try:
            for fn in os.listdir(EXPORTS_FOLDER):
                fp = os.path.join(EXPORTS_FOLDER, fn)
                if os.path.isfile(fp):
                    os.remove(fp)
        except Exception:
            pass

        success_msg = "Analysis history cleared successfully."
        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" or "application/json" in request.headers.get("Accept", ""):
            return jsonify({
                "success": True,
                "message": success_msg,
                "deleted_count": count
            }), 200
        
        flash(success_msg, "success")
    except Exception as e:
        err_msg = f"Failed to clear history: {str(e)}"
        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" or "application/json" in request.headers.get("Accept", ""):
            return jsonify({"success": False, "message": err_msg}), 500
        flash(err_msg, "danger")

    return redirect(url_for("history"))


@app.route("/api/history/export-json")
def export_history_json():
    """Exports all analysis records as a JSON file."""
    records = db.get_all_analyses(limit=5000)
    return jsonify({
        "application": "TextLens",
        "exported_at": datetime.now().isoformat(),
        "total_records": len(records),
        "records": records
    }), 200, {
        "Content-Disposition": "attachment; filename=textlens_history_export.json"
    }


@app.route("/model-performance")
def model_performance():
    """Model evaluation, benchmarks, confusion matrix, genre & LLM breakdowns."""
    model_info = model_service.get_model_info()
    eval_results = model_info.get("evaluation_results", {})
    
    # Check if evaluation file exists
    eval_path = os.path.join(os.path.dirname(__file__), "models", "evaluation_results.json")
    if not eval_results and os.path.exists(eval_path):
        try:
            with open(eval_path, "r", encoding="utf-8") as f:
                eval_results = json.load(f)
        except Exception:
            eval_results = {}

    return render_template(
        "model_performance.html",
        active_page="model_performance",
        model_info=model_info,
        eval_results=eval_results
    )


@app.route("/settings", methods=["GET", "POST"])
def settings():
    """User-focused settings: appearance, analysis preferences, privacy & notifications."""
    if request.method == "POST":
        data = request.get_json(silent=True) if request.is_json else request.form.to_dict()
        msg = "Settings updated successfully."
        if request.is_json or request.headers.get("X-Requested-With") == "XMLHttpRequest" or "application/json" in request.headers.get("Accept", ""):
            return jsonify({"success": True, "message": msg, "settings": data}), 200
        flash(msg, "success")
        return redirect(url_for("settings"))

    stats = db.get_dashboard_statistics()
    model_info = model_service.get_model_info()
    
    # Ensure strictly zero hardware telemetry in context or template rendering
    safe_model_info = {
        "active_model_name": model_info.get("active_model_name"),
        "active_model_type": model_info.get("active_model_type"),
        "vocab_size": model_info.get("vocab_size"),
        "has_upgraded": model_info.get("has_upgraded"),
        "has_transformer": model_info.get("has_transformer"),
        "has_baseline": model_info.get("has_baseline"),
        "evaluation_results": model_info.get("evaluation_results", {})
    }

    return render_template(
        "settings.html",
        active_page="settings",
        stats=stats,
        model_info=safe_model_info
    )


@app.route("/help")
def help_page():
    """Help and Support center: guides, FAQ, troubleshooting, methodology."""
    return render_template("help.html", active_page="help")


# -------------------------------------------------------------
# API & Export Routes
# -------------------------------------------------------------

@app.route("/report/<analysis_id>/ai")
def view_ai_report(analysis_id):
    """View dedicated TextLens AI Content Detection Report."""
    record = db.get_analysis_by_id(analysis_id)
    if not record or not record.get("details"):
        flash("Analysis report not found.", "warning")
        return redirect(url_for("document_analyzer"))

    details = record["details"]
    ai_data = details.get("ai_analysis")
    doc_metadata = _clean_doc_metadata(details.get("doc_metadata"), record=record, analysis_id=analysis_id)

    if not ai_data:
        # Synthesize from record if legacy
        ai_data = {
            "ai_percentage": record.get("ai_percentage", 0.0),
            "human_percentage": record.get("human_percentage", 100.0),
            "excluded_percentage": record.get("excluded_percentage", 0.0),
            "total_words": record.get("word_count", 0),
            "total_sentences": 0,
            "total_blocks": 0,
            "included_blocks": 0,
            "excluded_blocks": 0,
            "ai_matched_words": int(record.get("word_count", 0) * (record.get("ai_percentage", 0.0) / 100.0)),
            "flagged_blocks": [],
            "sentences": [],
            "methodology": {
                "content": "TextLens multi-layer statistical analysis.",
                "why_scores_vary": "Model feature differences.",
                "how_to_use": "Probabilistic assessment aid."
            }
        }

    return render_template(
        "ai_report.html",
        active_page="document_analyzer",
        ai_data=ai_data,
        doc_metadata=doc_metadata,
        record=record
    )


@app.route("/report/<analysis_id>/similarity")
def view_similarity_report(analysis_id):
    """View dedicated TextLens Similarity Report."""
    record = db.get_analysis_by_id(analysis_id)
    if not record or not record.get("details"):
        flash("Analysis report not found.", "warning")
        return redirect(url_for("document_analyzer"))

    details = record["details"]
    sim_data = details.get("similarity_analysis")
    doc_metadata = _clean_doc_metadata(details.get("doc_metadata"), record=record, analysis_id=analysis_id)

    if not sim_data:
        sim_data = similarity_engine._empty_result(record.get("word_count", 0), record.get("char_count", 0), {})
    else:
        sim_data = _ensure_similarity_annotations(sim_data, doc_metadata)

    return render_template(
        "similarity_report.html",
        active_page="document_analyzer",
        similarity_data=sim_data,
        doc_metadata=doc_metadata,
        record=record
    )


@app.route("/api/export/<analysis_id>/ai-pdf")
def export_ai_pdf(analysis_id):
    """Downloads the TextLens AI Content Detection Report PDF."""
    record = db.get_analysis_by_id(analysis_id)
    if not record:
        return jsonify({"error": "Analysis not found"}), 404

    details = record.get("details", {})
    ai_data = details.get("ai_analysis")
    doc_meta = _clean_doc_metadata(details.get("doc_metadata"), record=record, analysis_id=analysis_id)

    sub_id = doc_meta.get("display_id", "0000000")
    filename = f"AI_Content_Detection_Report_{sub_id}.pdf"
    file_path = os.path.join(EXPORTS_FOLDER, filename)

    if not os.path.exists(file_path):
        if not ai_data:
            ai_data = {
                "ai_percentage": record.get("ai_percentage", 0.0),
                "human_percentage": record.get("human_percentage", 100.0),
                "excluded_percentage": 0.0,
                "total_words": record.get("word_count", 0),
                "total_sentences": 0,
                "total_blocks": 0,
                "ai_matched_words": int(record.get("word_count", 0) * (record.get("ai_percentage", 0.0) / 100.0)),
                "flagged_blocks": [],
                "sentences": []
            }
        AIReportGenerator.generate_pdf(ai_data, doc_meta, file_path)

    with open(file_path, "rb") as pdf_file:
        payload = io.BytesIO(pdf_file.read())
    return send_file(payload, as_attachment=True, download_name=filename, mimetype="application/pdf")


@app.route("/api/export/<analysis_id>/similarity-pdf")
def export_similarity_pdf(analysis_id):
    """Downloads the TextLens Similarity Report PDF."""
    record = db.get_analysis_by_id(analysis_id)
    if not record:
        return jsonify({"error": "Analysis not found"}), 404

    details = record.get("details", {})
    sim_data = details.get("similarity_analysis")
    doc_meta = _clean_doc_metadata(details.get("doc_metadata"), record=record, analysis_id=analysis_id)

    sub_id = doc_meta.get("display_id", "0000000")
    filename = f"Similarity_Report_{sub_id}.pdf"
    file_path = os.path.join(EXPORTS_FOLDER, filename)

    if not os.path.exists(file_path):
        if not sim_data:
            sim_data = similarity_engine._empty_result(record.get("word_count", 0), record.get("char_count", 0), {})
        else:
            sim_data = _ensure_similarity_annotations(sim_data, doc_meta)
        SimilarityReportGenerator.generate_pdf(sim_data, doc_meta, file_path)

    with open(file_path, "rb") as pdf_file:
        payload = io.BytesIO(pdf_file.read())
    return send_file(payload, as_attachment=True, download_name=filename, mimetype="application/pdf")


@app.route("/api/export/<analysis_id>/markdown")
def export_markdown(analysis_id):
    """Exports and downloads analysis results as Markdown."""
    record = db.get_analysis_by_id(analysis_id)
    if not record or not record.get("details"):
        return jsonify({"error": "Analysis not found"}), 404

    details = record["details"]
    md_content = ReportGenerator.generate_markdown_report(details)

    doc_name = record.get("document_name", "analysis").replace(" ", "_")
    filename = f"TextLens_Report_{analysis_id}_{doc_name}.md"
    file_path = os.path.join(EXPORTS_FOLDER, filename)

    with open(file_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    with open(file_path, "rb") as md_file:
        payload = io.BytesIO(md_file.read())
    return send_file(payload, as_attachment=True, download_name=filename, mimetype="text/markdown")


@app.route("/api/export/<analysis_id>/pdf")
def export_pdf(analysis_id):
    """Exports and downloads analysis results as PDF."""
    record = db.get_analysis_by_id(analysis_id)
    if not record or not record.get("details"):
        return jsonify({"error": "Analysis not found"}), 404

    details = record["details"]
    doc_name = record.get("document_name", "analysis").replace(" ", "_")
    filename = f"TextLens_Report_{analysis_id}_{doc_name}.pdf"
    file_path = os.path.join(EXPORTS_FOLDER, filename)

    ReportGenerator.generate_pdf_report(details, file_path)

    with open(file_path, "rb") as pdf_file:
        payload = io.BytesIO(pdf_file.read())
    return send_file(payload, as_attachment=True, download_name=filename, mimetype="application/pdf")


@app.route("/api/analyze-text", methods=["POST"])
def api_analyze_text():
    """REST endpoint for text analysis."""
    data = request.get_json(silent=True) or request.form
    text = data.get("text", "").strip()

    if not text:
        return jsonify({"error": "No text provided"}), 400

    analysis_id = f"api_{uuid.uuid4().hex[:10]}"
    chunks = text_analyzer.chunk_text(text, source_ref="API Input")
    if not chunks:
        chunks = [{
            "chunk_id": 1,
            "text": text,
            "word_count": len(text.split()),
            "char_count": len(text),
            "source_ref": "API Input",
            "page_num": None
        }]

    chunk_texts = [c["text"] for c in chunks]
    probs = model_service.predict_batch_proba(chunk_texts)

    for c, p in zip(chunks, probs):
        c["ai_probability"] = p["ai_probability"]
        c["human_probability"] = p["human_probability"]
        cat, is_uncertain = text_analyzer.classify_probability(p["ai_probability"])
        c["classification"] = cat
        c["is_uncertain"] = is_uncertain
        c["confidence"] = round(max(p["ai_probability"], p["human_probability"]) * 100, 1)

    result = text_analyzer.aggregate_analysis(
        chunks,
        doc_metadata={
            "analysis_id": analysis_id,
            "filename": "API Input",
            "input_type": "api",
            "model_version": model_service.get_model_info().get("active_model_name")
        }
    )

    db.save_analysis(
        analysis_id=analysis_id,
        input_type="api",
        document_name="API Input",
        word_count=result["total_words"],
        char_count=result["total_chars"],
        ai_percentage=result["ai_percentage"],
        human_percentage=result["human_percentage"],
        uncertain_percentage=result["uncertain_percentage"],
        overall_prediction=result["overall_prediction"],
        confidence=result["confidence"],
        model_version=model_service.get_model_info().get("active_model_name", "TextLens v2.0"),
        passages_count=result["total_passages"],
        details=result
    )

    return jsonify(result)


# -------------------------------------------------------------
# Main Application Entrypoint
# -------------------------------------------------------------
if __name__ == "__main__":
    import sys
    print("http://127.0.0.1:5000/")
    sys.stdout.flush()
    app.run(host="127.0.0.1", port=5000, debug=False)
