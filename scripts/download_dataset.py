from pathlib import Path
from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "Datasets"

REPO_ID = "Majkel1337/Detect-AI"

def download_dataset():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)

    existing = list(DATASET_DIR.glob("dataset_*.parquet"))

    if len(existing) == 30:
        print("All 30 dataset partitions already exist.")
        return

    print("Downloading dataset from Hugging Face...")
    print("Download size: approximately 7.23 GB")

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        allow_patterns=["dataset_*.parquet"],
        local_dir=str(DATASET_DIR)
    )

    downloaded = list(DATASET_DIR.glob("dataset_*.parquet"))
    print(f"Downloaded partitions: {len(downloaded)}")

    if len(downloaded) != 30:
        raise RuntimeError("Dataset download is incomplete.")

    print("Dataset download completed successfully.")

if __name__ == "__main__":
    download_dataset()
