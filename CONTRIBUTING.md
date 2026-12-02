# Contributing

## Development Setup

Create a virtual environment, install `requirements.txt`, and run `python app.py`.

## Validation

Run the Python compile check and unittest suite before submitting changes:

```powershell
python -m compileall -q app.py database.py document_processor.py train_model.py train_ensemble.py services scripts
python -m unittest discover -p "test_*.py"
```

Do not commit datasets, raw exports, local databases, virtual environments, API keys, or credentials.

Do not commit regenerated model artifacts unless the intended retraining change is explicitly reviewed and the repository is prepared for binary updates.
