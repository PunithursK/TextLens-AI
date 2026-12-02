# Dataset Setup

The original Hugging Face dataset is optional and is not required for application startup.

## Download

```powershell
python scripts\download_dataset.py
```

This downloads `dataset_000.parquet` through `dataset_029.parquet` to `Datasets/`.

## Verify

```powershell
python scripts\download_dataset.py --verify-only
```

Verification checks the exact 30 filenames and opens every file with PyArrow.

## Process

```powershell
python services\dataset_processor.py --target-samples 100000
```

The processor requires `text`, `source`, and `genre` columns. It creates train, validation, and test Parquet splits and writes reports under `dataset/`.

## Train

```powershell
python train_model.py
python train_ensemble.py
```

Do not run retraining without enough disk and memory. Both training scripts consume the generated splits and overwrite model artifacts.
