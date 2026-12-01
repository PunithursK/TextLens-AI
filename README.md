# TextLens — AI Content Detection & Document Similarity Platform

TextLens is a Flask web application for statistical AI text analysis, multi-page PDF and DOCX processing, and local corpus similarity screening. Built with **Python Flask**, **PyMuPDF**, **python-docx**, and **Scikit-Learn**, TextLens generates two separate analytical outputs and downloadable A4 PDF reports for uploaded documents: an **AI Content Detection Report** and a **Similarity Report**.

---

## 1. Key Capabilities

- **Multi-Layer V3 Ensemble**: Combines a 35,000-feature sublinear TF-IDF model with 73 linguistic, perplexity-proxy, burstiness, stylometric, and structural features under isotonic calibration (`0.39 – 0.78` uncertain band).
- **Separate Dual Reporting**:
  - **AI Content Detection Report**: Document-level and block/sentence-level AI signal scores, passage breakdowns, and full annotated document views/PDFs.
  - **Similarity Report**: Overlapping normalized n-gram shingle detection (`n = 8`) against indexed reference files in `corpus/`, configurable quote/bibliography/short-match (< 14 words) exclusions, real verbatim vs near-match breakdowns, and full inline document highlighting in HTML and PDF.
- **Document Processing (`.pdf` & `.docx`)**: Extracts pages, headings, paragraphs, tables, and embedded document author/title metadata using PyMuPDF and `python-docx`, flagging blank or image-only PDF pages.
- **SQLite History & Export**: Stores analysis history locally in `database/textlens.db` with search, filtering, per-record view, delete/clear controls, JSON export, Markdown export, and separate AI & Similarity PDF exports.
- **Dark-First & Light Themes**: Responsive UI supporting both dark obsidian and light modes.

---

## 2. Verified Benchmark Results

Evaluated on a balanced holdout test set of **10,000 samples** (5,000 human / 5,000 AI across 15 LLM identifiers) derived from the `Majkel1337/Detect-AI` dataset (stratified `80,000` train / `10,000` val / `10,000` test split):

| Metric | Legacy Baseline (5K) | Upgraded TF-IDF V2 (35K) | Active Ensemble V3 (74 Features) |
| :--- | :---: | :---: | :---: |
| **Test Accuracy** | 51.78% | 89.74% | **90.93%** |
| **Weighted F1-Score** | 44.34% | 89.74% | **90.93%** |
| **ROC-AUC** | 0.5216 | 0.9663 | **0.9700** |
| **Brier Score** | 0.3013 | 0.0727 | **0.0685** |

---

## 3. Project Structure

```
AI-Text-Detector-main/
├── app.py                              # Flask web routes, document pipeline & export APIs
├── database.py                         # Compatibility shim exposing database.db APIs
├── document_processor.py               # Strict PDF/DOCX file validation
├── requirements.txt                    # Python dependencies
├── train_model.py                      # Baseline & V2 TF-IDF training/evaluation
├── train_ensemble.py                   # V3 74-feature ensemble training & calibration
├── scripts/
│   ├── download_dataset.py             # Raw dataset downloader from Hugging Face
│   └── seed_corpus.py                  # Seed script for local similarity corpus
├── services/
│   ├── model_service.py                # Model loading and inference engine
│   ├── text_analyzer.py                # Sentence chunking & block/word aggregation
│   ├── linguistic_features.py          # 73 stylometric, burstiness & perplexity features
│   ├── similarity_engine.py            # Local corpus n-gram shingling & inline span builder
│   ├── document_extractor.py           # PDF/DOCX text & metadata extraction
│   ├── markdown_converter.py           # Structured Markdown converter
│   ├── ai_report_generator.py          # Multi-page A4 AI Content Detection PDF generator
│   ├── similarity_report_generator.py  # Multi-page A4 Similarity PDF generator
│   ├── report_generator.py             # Legacy plain-text/passage MD & PDF exporter
│   └── dataset_processor.py            # PyArrow streaming processor
├── corpus/                             # Indexed local reference documents (.json)
├── dataset/
│   ├── processed/                      # Stratified train/val/test parquet splits
│   └── reports/                        # Dataset and evaluation markdown/json reports
├── Datasets/                           # Raw downloaded partitions (git-ignored, local only)
├── models/                             # Saved model artifacts & evaluation_results.json
├── database/                           # SQLite schema manager (db.py) & local DB
├── templates/                          # Jinja2 HTML templates
└── static/                             # CSS, JS, and official brand logo/favicon assets
```

---

## 4. Setup & Running

### Install Dependencies
```powershell
pip install -r requirements.txt
```

### Run the Web Application
```powershell
python app.py
```
Open `http://127.0.0.1:5000/` in your browser.

### Run Automated Test Suites
```powershell
python -m unittest discover -p "test_*.py"
```

---

## 5. Limitations & Responsible Use

AI detection models measure statistical regularity (predictability, sentence variance, and stylometric balance) rather than ground-truth authorship. Similarity results reflect overlap only with documents indexed in `corpus/`. Automated scores should always be reviewed alongside draft history, source citations, and human judgment.
