import argparse
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "Datasets"
REPO_ID = "Majkel1337/Detect-AI"
PARTITION_NAMES = [f"dataset_{index:03d}.parquet" for index in range(30)]


def verify_dataset(dataset_dir: Path) -> list[Path]:
    missing = [name for name in PARTITION_NAMES if not (dataset_dir / name).is_file()]
    if missing:
        raise RuntimeError(
            "Dataset download is incomplete. Missing: " + ", ".join(missing)
        )

    invalid = []
    for name in PARTITION_NAMES:
        path = dataset_dir / name
        try:
            pq.ParquetFile(path).metadata.num_rows
        except Exception as exc:
            invalid.append(f"{name}: {exc}")
    if invalid:
        raise RuntimeError("Invalid or corrupted Parquet partitions:\n" + "\n".join(invalid))
    return [dataset_dir / name for name in PARTITION_NAMES]


def download_dataset(
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    repo_id: str = REPO_ID,
    verify_only: bool = False,
) -> list[Path]:
    dataset_dir.mkdir(parents=True, exist_ok=True)

    if verify_only:
        return verify_dataset(dataset_dir)

    print("Dataset size: approximately 7.23 GB")
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        allow_patterns=["dataset_*.parquet"],
        local_dir=str(dataset_dir),
    )

    downloaded = verify_dataset(dataset_dir)
    print(f"Verified 30 dataset partitions in {dataset_dir}")
    return downloaded


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and verify the TextLens training dataset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--repo-id", default=REPO_ID)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    download_dataset(args.output_dir, args.repo_id, args.verify_only)
