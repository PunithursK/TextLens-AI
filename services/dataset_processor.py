"""
High-Performance Dataset Processor for TextLens AI Text Detector.
Handles discovery, PyArrow streaming, cleaning, deduplication, balanced sampling,
and stratified train/val/test splitting across all 30 Majkel1337/Detect-AI partitions.
"""

import os
import glob
import re
import hashlib
import json
import random
import argparse
from pathlib import Path
from typing import Dict, List
import pyarrow.parquet as pq
import pandas as pd
from sklearn.model_selection import train_test_split


def clean_text_preserve_structure(text: str) -> str:
    """
    Cleans text while preserving meaningful punctuation, sentence structure,
    casing, contractions, and paragraph flows.
    """
    if not isinstance(text, str):
        return ""
    # Normalize unicode whitespace
    text = re.sub(r'[\r\t\f\v]', ' ', text)
    # Remove control characters except standard newlines
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', text)
    # Normalize multiple newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Normalize spaces
    text = re.sub(r' {2,}', ' ', text)
    return text.strip()


class DatasetProcessor:
    def __init__(self, dataset_dir: str = None, output_dir: str = None, reports_dir: str = None):
        project_root = Path(__file__).resolve().parent.parent
        self.dataset_dir = str(Path(dataset_dir) if dataset_dir else project_root / "Datasets")
        self.output_dir = str(Path(output_dir) if output_dir else project_root / "dataset" / "processed")
        self.reports_dir = str(Path(reports_dir) if reports_dir else project_root / "dataset" / "reports")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.reports_dir, exist_ok=True)

    def discover_files(self) -> List[str]:
        expected = [os.path.join(self.dataset_dir, f"dataset_{index:03d}.parquet") for index in range(30)]
        missing = [path for path in expected if not os.path.isfile(path)]
        if missing:
            raise FileNotFoundError(
                "No complete 30-partition dataset found. Missing: "
                + ", ".join(os.path.basename(path) for path in missing)
            )
        files = expected
        return files

    def process_and_sample(self, target_samples: int = 100000, min_chars: int = 35, min_words: int = 6) -> Dict:
        files = self.discover_files()
        if not files:
            raise FileNotFoundError(f"No parquet files found in {self.dataset_dir}")

        total_discovered_rows = 0
        file_metadata = []
        for f in files:
            try:
                pf = pq.ParquetFile(f)
                nrows = pf.metadata.num_rows
                required = {"text", "source", "genre"}
                if not required.issubset(set(pf.schema_arrow.names)):
                    raise ValueError(
                        f"{os.path.basename(f)} missing required columns: "
                        f"{sorted(required - set(pf.schema_arrow.names))}"
                    )
                total_discovered_rows += nrows
                file_metadata.append({"file": os.path.basename(f), "rows": nrows})
            except Exception as exc:
                raise RuntimeError(f"Cannot read Parquet partition {f}: {exc}") from exc

        print(f"Discovered {len(files)} parquet files with {total_discovered_rows:,} total rows.", flush=True)
        print(f"Targeting a balanced representative extraction of {target_samples:,} high-quality samples.", flush=True)

        target_human_total = target_samples // 2
        target_ai_total = target_samples // 2

        # Files 0-10 contain human; Files 10-29 contain AI
        human_files = [f for f in files if any(f.endswith(f"dataset_{i:03d}.parquet") for i in range(11))]
        ai_files = [f for f in files if any(f.endswith(f"dataset_{i:03d}.parquet") for i in range(10, 30))]

        target_human_per_file = (target_human_total // len(human_files)) + 150
        target_ai_per_file = (target_ai_total // len(ai_files)) + 150

        seen_hashes = set()
        collected_human = []
        collected_ai = []
        total_scanned = 0
        total_rejected_empty_or_short = 0
        total_rejected_duplicates = 0

        source_stats = {}
        genre_stats = {}

        for file_idx, f_path in enumerate(files):
            fname = os.path.basename(f_path)
            pf = pq.ParquetFile(f_path)
            
            file_human = []
            file_ai = []
            
            for rg_idx in range(pf.num_row_groups):
                rg_table = pf.read_row_group(rg_idx, columns=['text', 'source', 'genre'])
                total_scanned += rg_table.num_rows

                texts = rg_table['text'].to_pylist()
                sources = rg_table['source'].to_pylist()
                genres = rg_table['genre'].to_pylist()

                for raw_text, source_val, genre_val in zip(texts, sources, genres):
                    if not raw_text or not isinstance(raw_text, str):
                        total_rejected_empty_or_short += 1
                        continue

                    cleaned = clean_text_preserve_structure(raw_text)
                    c_len = len(cleaned)
                    if c_len < min_chars:
                        total_rejected_empty_or_short += 1
                        continue
                    
                    words = cleaned.split()
                    if len(words) < min_words:
                        total_rejected_empty_or_short += 1
                        continue

                    # Strict deduplication using SHA-256
                    text_hash = hashlib.sha256(cleaned.encode('utf-8')).hexdigest()
                    if text_hash in seen_hashes:
                        total_rejected_duplicates += 1
                        continue
                    seen_hashes.add(text_hash)

                    src_str = str(source_val).strip() if source_val is not None else ""
                    gen_str = str(genre_val) if genre_val is not None else "general"
                    src_lower = src_str.lower()
                    if src_lower == "human":
                        is_human = True
                        label = 0
                    elif src_lower and src_lower not in {"unknown", "none", "null"}:
                        is_human = False
                        label = 1
                    else:
                        total_rejected_empty_or_short += 1
                        continue

                    record = {
                        "text": cleaned,
                        "label": label,
                        "source": src_str,
                        "genre": gen_str,
                        "char_count": c_len,
                        "word_count": len(words)
                    }

                    if is_human and len(file_human) < target_human_per_file and len(collected_human) + len(file_human) < target_human_total + 1000:
                        file_human.append(record)
                    elif (not is_human) and len(file_ai) < target_ai_per_file and len(collected_ai) + len(file_ai) < target_ai_total + 1000:
                        file_ai.append(record)

                    if len(file_human) >= target_human_per_file and (len(file_ai) >= target_ai_per_file or len(file_ai) == 0):
                        if any(f_path.endswith(f"dataset_{i:03d}.parquet") for i in range(10)):
                            break
                    if len(file_ai) >= target_ai_per_file:
                        break

                if any(f_path.endswith(f"dataset_{i:03d}.parquet") for i in range(10)) and len(file_human) >= target_human_per_file:
                    break
                if (not any(f_path.endswith(f"dataset_{i:03d}.parquet") for i in range(11))) and len(file_ai) >= target_ai_per_file:
                    break

            collected_human.extend(file_human)
            collected_ai.extend(file_ai)
            print(f"[{file_idx + 1:02d}/{len(files)}] {fname}: extracted {len(file_human)} human, {len(file_ai)} AI samples.", flush=True)

        # Balance classes exactly
        min_class_len = min(len(collected_human), len(collected_ai))
        final_sample_size = min(min_class_len, target_samples // 2)

        random.seed(42)
        random.shuffle(collected_human)
        random.shuffle(collected_ai)

        balanced_data = collected_human[:final_sample_size] + collected_ai[:final_sample_size]
        random.shuffle(balanced_data)

        df = pd.DataFrame(balanced_data)
        total_retained = len(df)
        print(f"\nFinal retained balanced samples: {total_retained:,} (50% Human / 50% AI)", flush=True)

        for _, row in df.iterrows():
            s = row['source']
            g = row['genre']
            source_stats[s] = source_stats.get(s, 0) + 1
            genre_stats[g] = genre_stats.get(g, 0) + 1

        # Train (80%), Val (10%), Test (10%) Stratified Split
        train_df, temp_df = train_test_split(
            df, test_size=0.20, random_state=42, stratify=df['label']
        )
        val_df, test_df = train_test_split(
            temp_df, test_size=0.50, random_state=42, stratify=temp_df['label']
        )

        train_path = os.path.join(self.output_dir, "train.parquet")
        val_path = os.path.join(self.output_dir, "val.parquet")
        test_path = os.path.join(self.output_dir, "test.parquet")

        train_df.to_parquet(train_path, index=False)
        val_df.to_parquet(val_path, index=False)
        test_df.to_parquet(test_path, index=False)

        summary = {
            "dataset_name": "Majkel1337/Detect-AI",
            "total_files_discovered": len(files),
            "total_records_discovered": total_discovered_rows,
            "total_records_scanned": total_scanned,
            "rejected_empty_or_too_short": total_rejected_empty_or_short,
            "rejected_duplicates": total_rejected_duplicates,
            "total_retained_samples": total_retained,
            "splits": {
                "train_samples": len(train_df),
                "val_samples": len(val_df),
                "test_samples": len(test_df)
            },
            "class_distribution": {
                "human": int((df['label'] == 0).sum()),
                "ai": int((df['label'] == 1).sum())
            },
            "source_distribution": source_stats,
            "genre_distribution": genre_stats,
            "files": file_metadata
        }

        summary_json_path = os.path.join(self.reports_dir, "dataset_summary.json")
        with open(summary_json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        md_report_path = os.path.join(self.reports_dir, "DATASET_REPORT.md")
        with open(md_report_path, "w", encoding="utf-8") as f:
            f.write("# Dataset Processing & Stratified Splitting Report\n\n")
            f.write(f"- **Total Discovered Parquet Partitions**: {len(files)} (Complete partitions 0 to 29)\n")
            f.write(f"- **Total Verified Rows**: {total_discovered_rows:,}\n")
            f.write(f"- **Total Rows Scanned in Pipeline**: {total_scanned:,}\n")
            f.write(f"- **Rejected (Short / Null / Invalid)**: {total_rejected_empty_or_short:,}\n")
            f.write(f"- **Rejected (Exact Duplicate Hashes)**: {total_rejected_duplicates:,}\n")
            f.write(f"- **Total Balanced Retained Samples**: {total_retained:,}\n\n")
            f.write("## 1. Data Splits & Leakage Prevention\n")
            f.write(f"- **Training Set (80%)**: {len(train_df):,} samples\n")
            f.write(f"- **Validation Set (10%)**: {len(val_df):,} samples\n")
            f.write(f"- **Independent Test Set (10%)**: {len(test_df):,} samples\n")
            f.write("- **Leakage Guard**: Full SHA-256 hash deduplication ensures zero text overlap across splits.\n\n")
            f.write("## 2. Class Balance\n")
            f.write(f"- Human (label=0): {(df['label'] == 0).sum():,} ({((df['label'] == 0).sum() / total_retained)*100:.1f}%)\n")
            f.write(f"- AI (label=1): {(df['label'] == 1).sum():,} ({((df['label'] == 1).sum() / total_retained)*100:.1f}%)\n\n")
            f.write("## 3. All Generating LLMs Represented\n")
            for src, count in sorted(source_stats.items(), key=lambda x: x[1], reverse=True)[:25]:
                f.write(f"- `{src}`: {count:,}\n")
            f.write("\n## 4. Genre Distribution\n")
            for g, count in sorted(genre_stats.items(), key=lambda x: x[1], reverse=True):
                f.write(f"- `{g}`: {count:,}\n")

        print(f"\nSaved processed datasets to {self.output_dir}", flush=True)
        print(f"Saved dataset summary to {summary_json_path} and {md_report_path}", flush=True)
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process downloaded TextLens Parquet partitions.")
    parser.add_argument("--dataset-dir", default=str(Path(__file__).resolve().parent.parent / "Datasets"))
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent.parent / "dataset" / "processed"))
    parser.add_argument("--reports-dir", default=str(Path(__file__).resolve().parent.parent / "dataset" / "reports"))
    parser.add_argument("--target-samples", type=int, default=100000)
    args = parser.parse_args()
    processor = DatasetProcessor(args.dataset_dir, args.output_dir, args.reports_dir)
    processor.process_and_sample(target_samples=args.target_samples)
