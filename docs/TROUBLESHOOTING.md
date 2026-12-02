# Troubleshooting

## Application does not start

- Confirm activation of `.venv`.
- Run `pip install -r requirements.txt`.
- Run `python app.py` from the repository root.
- Confirm `models/trained_model/ensemble_model.pkl` and `models/trained_model/ensemble_scaler.pkl` exist.

## Predictions return neutral results

Confirm all pretrained artifacts exist and are readable. Loading failures are written to the application log.

## Document extraction fails

Confirm the file is a valid PDF or DOCX and is below the 35 MB upload limit. Password-protected PDFs and image-only PDF pages may require manual review.

## Dataset commands fail

Confirm internet access and Hugging Face availability. Re-run the downloader to resume or verify; then run the processor.

## Tests alter local history

The destructive integration suites are configured to use temporary SQLite databases and temporary export directories. Stop the application before testing and verify `database/textlens.db` remains unchanged.
