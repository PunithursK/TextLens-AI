# TextLens AI

TextLens AI is a local Flask application for statistical AI text detection, PDF/DOCX document analysis, similarity screening, and SQLite-backed history management. It uses pretrained Scikit-Learn artifacts included in this repository and does not require the 7.23 GB training dataset for normal use.

## Main Features

- Direct text analysis and document-level AI probability
- PDF and DOCX extraction with metadata and page-aware processing
- 74-feature ensemble inference: one TF-IDF probability signal plus 73 linguistic features
- Local corpus similarity with n-gram matching and inline annotations
- AI and similarity PDF/Markdown exports
- SQLite history, filtering, record viewing, deletion, and JSON export
- Dark and light interface themes

## Screenshots

Add screenshots here after capturing the running application.

Suggested pages: homepage, text detector, document analyzer, similarity report, history, and model performance.

## Technology Stack

- Python and Flask
- Scikit-Learn and NumPy
- Pandas and PyArrow
- PyMuPDF and python-docx
- SQLite
- Jinja2, HTML, CSS, and JavaScript

## System Requirements

- Windows 10/11 for the commands below
- Python 3.11 or newer recommended
- 4 GB RAM minimum; 8 GB or more recommended
- 500 MB free disk space for the application environment and models
- A 7.23 GB or larger disk allocation only if retraining

The model loading code is tested with Python 3.14 in this workspace. For a conventional environment, Python 3.11 or 3.12 is also recommended where package wheels are available.

## Installation on Windows PowerShell

```powershell
git clone https://github.com/PunithursK/TextLens-AI.git
cd TextLens-AI

python -m venv .venv
.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks script activation, use Command Prompt activation:

```bat
.venv\Scripts\activate.bat
```

Verify that the pretrained artifacts exist:

```powershell
Test-Path models\trained_model\ensemble_model.pkl
Test-Path models\trained_model\ensemble_scaler.pkl
Test-Path models\trained_model\upgraded_model.pkl
Test-Path models\trained_model\vectorizer.pkl
```

The SQLite database and upload folders are initialized on first application startup. No manual database migration command is required.

Optional environment overrides are supported through `TEXTLENS_DB_PATH`, `TEXTLENS_UPLOAD_DIR`, and `TEXTLENS_EXPORT_DIR`. The application does not load a `.env` file automatically.

## Run the Application

```powershell
python app.py
```

Open `http://127.0.0.1:5000/` in a browser.

Optional: seed the bundled local reference corpus:

```powershell
python scripts\seed_corpus.py
```

## Running Tests

```powershell
python -m unittest discover -p "test_*.py"
```

Several suites perform integration operations against the repository SQLite database and export directories. Review test configuration before running them against user data. They do not download datasets or retrain models.

## Model Architecture

The active ensemble uses:

- a 35,000-feature TF-IDF vectorizer using unigrams/bigrams and sublinear term frequency
- a sigmoid-calibrated Logistic Regression probability as Layer 1
- 73 linguistic features covering perplexity proxies, burstiness, stylometry, and document structure
- a standardized 74-feature feature matrix
- a calibrated ensemble classifier

Inference uses sigmoid-calibrated probabilities. The ensemble metadata defines human/AI thresholds of 0.39 and 0.78; scores between those values are uncertain.

Model artifacts are loaded from `models/` using absolute paths derived from the project root, so startup does not depend on the current terminal directory.

## Evaluation Results

Verified holdout metrics stored in `models/evaluation_results.json`:

| Model | Test Accuracy | Weighted F1 | ROC-AUC | Brier Score |
|---|---:|---:|---:|---:|
| Legacy baseline | 51.78% | 44.34% | 0.5216 | 0.3013 |
| Upgraded TF-IDF V2 | 89.74% | 89.74% | 0.9663 | 0.0727 |
| Ensemble V3 | 90.93% | 90.93% | 0.9700 | 0.0685 |

The metrics are for the independent 10,000-sample holdout test split. The ensemble metadata also reports an expected calibration error of 0.0237. Detailed genre, source, and length breakdowns are in the JSON artifact.

## Dataset Workflow

The original `Majkel1337/Detect-AI` dataset is not included in GitHub. Normal application use requires only the source code and pretrained files in `models/`.

Dataset retraining is optional. The workflow is:

```powershell
python scripts\download_dataset.py
python services\dataset_processor.py --target-samples 100000
python train_model.py
python train_ensemble.py
```

To verify an existing download without downloading again:

```powershell
python scripts\download_dataset.py --verify-only
```

The downloader requires all expected partition names `dataset_000.parquet` through `dataset_029.parquet` and verifies that each file can be opened as Parquet.

The processor expects `text`, `source`, and `genre` columns. It cleans, deduplicates, balances, and writes:

- `dataset/processed/train.parquet`
- `dataset/processed/val.parquet`
- `dataset/processed/test.parquet`
- `dataset/reports/dataset_summary.json`
- `dataset/reports/DATASET_REPORT.md`

Raw and processed datasets are intentionally excluded from Git.

## Project Structure

```text
app.py
database.py
document_processor.py
train_model.py
train_ensemble.py
requirements.txt
database/
models/
corpus/
scripts/
services/
static/
templates/
tests or test_*.py
```

## API Documentation

The application exposes Flask routes under `/`, `/detector`, `/document-analyzer`, `/history`, `/model-performance`, `/settings`, `/help`, and report/export endpoints. JSON endpoints include `/api/analyze-text`, `/api/history/export-json`, and `/api/history/clear`.

## Troubleshooting

- `pip install` wheel failures: upgrade pip and use a supported Python version.
- Missing ensemble artifacts: do not delete `models/`; restore the model files from Git.
- `No parquet files found`: run the optional downloader and processor.
- Database locked: stop duplicate app processes and rerun `python app.py`.
- PDF/DOCX extraction failure: confirm PyMuPDF and python-docx installed and the file is not password-protected.

See [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) for additional checks.

## Dataset Attribution and Licensing

Dataset source: [Majkel1337/Detect-AI](https://huggingface.co/datasets/Majkel1337/Detect-AI).

Review the Hugging Face dataset card and its current terms before downloading or redistribution. Dataset files must remain outside GitHub.

## Project License

No project LICENSE has been added because the intended open-source license has not been specified. Do not assume that unlicensed source code is available for unrestricted reuse.

## Author

Punithurs K

GitHub: [PunithursK](https://github.com/PunithursK)

## Responsible Use

AI detection is statistical and may be wrong. Results should be reviewed with author history, citations, and human judgment. Similarity results only describe overlap with files indexed in `corpus/`.
