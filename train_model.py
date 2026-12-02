"""
Train Model & Evaluation Pipeline for TextLens AI Text Detector.
Trains an upgraded, calibrated NLP classifier on the full 100,000 balanced
sample dataset across all 30 partitions. Benchmarks legacy baseline, V1 model,
and the new V2 model on an independent holdout test set of 10,000 samples.
"""

import os
import re
import json
import pickle
from datetime import datetime
from typing import Dict, Any

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)


def clean_text_for_training(text: str) -> str:
    """Cleans text for training while keeping critical punctuation and contractions."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[\r\t\f\v]', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9\s.,!?\'"-]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def evaluate_model_performance(model, vectorizer, test_df: pd.DataFrame, model_name: str = "Model") -> Dict[str, Any]:
    """Computes comprehensive evaluation metrics on the independent test set."""
    print(f"\n--- Evaluating {model_name} on Test Set ({len(test_df):,} samples) ---", flush=True)
    
    cleaned_texts = [clean_text_for_training(t) for t in test_df['text']]
    X_test = vectorizer.transform(cleaned_texts)
    y_true = test_df['label'].to_numpy()

    y_pred = model.predict(X_test)
    
    # Probabilities
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_test)
        y_prob = probs[:, 1]
        try:
            auc = float(roc_auc_score(y_true, y_prob))
        except Exception:
            auc = None
    else:
        y_prob = None
        auc = None

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    
    prec_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred).tolist()

    print(f"Accuracy:  {acc*100:.2f}%", flush=True)
    print(f"Precision: {prec_macro*100:.2f}% (Macro) | {prec_weighted*100:.2f}% (Weighted)", flush=True)
    print(f"Recall:    {rec_macro*100:.2f}% (Macro) | {rec_weighted*100:.2f}% (Weighted)", flush=True)
    print(f"F1 Score:  {f1_macro*100:.2f}% (Macro) | {f1_weighted*100:.2f}% (Weighted)", flush=True)
    if auc is not None:
        print(f"ROC-AUC:   {auc:.4f}", flush=True)
    print(f"Confusion Matrix (TN, FP / FN, TP):\n  Human: {cm[0]}\n  AI:    {cm[1]}", flush=True)

    # Sub-evaluations across genres
    genre_metrics = {}
    if 'genre' in test_df.columns:
        for genre, g_df in test_df.groupby('genre'):
            if len(g_df) >= 20 and len(g_df['label'].unique()) > 1:
                g_texts = [clean_text_for_training(t) for t in g_df['text']]
                g_X = vectorizer.transform(g_texts)
                g_pred = model.predict(g_X)
                g_acc = float(accuracy_score(g_df['label'], g_pred))
                g_f1 = float(f1_score(g_df['label'], g_pred, average="weighted", zero_division=0))
                genre_metrics[genre] = {"samples": len(g_df), "accuracy": round(g_acc, 4), "f1": round(g_f1, 4)}

    # Sub-evaluations across top sources
    source_metrics = {}
    if 'source' in test_df.columns:
        for src, s_df in test_df.groupby('source'):
            if len(s_df) >= 25:
                s_texts = [clean_text_for_training(t) for t in s_df['text']]
                s_X = vectorizer.transform(s_texts)
                s_pred = model.predict(s_X)
                s_acc = float(accuracy_score(s_df['label'], s_pred))
                source_metrics[src] = {"samples": len(s_df), "accuracy": round(s_acc, 4)}

    return {
        "model_name": model_name,
        "test_samples": len(test_df),
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "roc_auc": round(auc, 4) if auc is not None else None,
        "confusion_matrix": {
            "true_human_pred_human": cm[0][0],
            "true_human_pred_ai": cm[0][1],
            "true_ai_pred_human": cm[1][0],
            "true_ai_pred_ai": cm[1][1]
        },
        "genre_breakdown": genre_metrics,
        "source_breakdown": source_metrics
    }


def train_and_evaluate_all():
    train_path = "dataset/processed/train.parquet"
    val_path = "dataset/processed/val.parquet"
    test_path = "dataset/processed/test.parquet"

    print("\nLoading processed splits from dataset/processed/...", flush=True)
    train_df = pd.read_parquet(train_path)
    val_df = pd.read_parquet(val_path)
    test_df = pd.read_parquet(test_path)

    print(f"Train split: {len(train_df):,} samples ({((train_df['label']==0).sum())} Human / {((train_df['label']==1).sum())} AI)", flush=True)
    print(f"Val split:   {len(val_df):,} samples ({((val_df['label']==0).sum())} Human / {((val_df['label']==1).sum())} AI)", flush=True)
    print(f"Test split:  {len(test_df):,} samples ({((test_df['label']==0).sum())} Human / {((test_df['label']==1).sum())} AI)", flush=True)

    results = {
        "timestamp": datetime.now().isoformat(),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
        "test_samples": len(test_df),
        "models": {}
    }

    # 1. EVALUATE BASELINE (OLD) MODEL
    baseline_model_path = "models/baseline/model.pkl"
    baseline_vec_path = "models/baseline/vectorizer.pkl"
    if os.path.exists(baseline_model_path) and os.path.exists(baseline_vec_path):
        try:
            with open(baseline_model_path, "rb") as f:
                base_m = pickle.load(f)
            with open(baseline_vec_path, "rb") as f:
                base_v = pickle.load(f)
            baseline_results = evaluate_model_performance(base_m, base_v, test_df, model_name="Baseline TF-IDF (Legacy 5K)")
            results["models"]["baseline"] = baseline_results
        except Exception as e:
            print(f"Could not evaluate baseline model: {e}", flush=True)

    # 2. EVALUATE PRESERVED UPGRADED V1 MODEL
    v1_m = None
    v1_v = None
    v1_model_path = "models/baseline/upgraded_v1_model.pkl"
    v1_vec_path = "models/baseline/upgraded_v1_vectorizer.pkl"
    if os.path.exists(v1_model_path) and os.path.exists(v1_vec_path):
        try:
            with open(v1_model_path, "rb") as f:
                v1_m = pickle.load(f)
            with open(v1_vec_path, "rb") as f:
                v1_v = pickle.load(f)
            v1_results = evaluate_model_performance(v1_m, v1_v, test_df, model_name="TextLens Upgraded V1 (25K Features)")
            results["models"]["upgraded_v1"] = v1_results
        except Exception as e:
            print(f"Could not evaluate V1 model: {e}", flush=True)

    # 3. TRAIN UPGRADED V2 MODEL (35,000 features, trained on 80,000 samples across all 30 partitions)
    print("\n" + "="*50, flush=True)
    print("TRAINING TEXTLENS UPGRADED V2 MODEL (35K Features, 80K Samples)", flush=True)
    print("="*50, flush=True)

    train_cleaned = [clean_text_for_training(t) for t in train_df['text']]

    print("Building expanded 35,000-feature TF-IDF Vectorizer (unigrams + bigrams, sublinear TF)...", flush=True)
    vectorizer_v2 = TfidfVectorizer(
        max_features=35000,
        ngram_range=(1, 2),
        sublinear_tf=True,
        min_df=3,
        max_df=0.90,
        stop_words='english'
    )

    X_train = vectorizer_v2.fit_transform(train_cleaned)
    y_train = train_df['label'].to_numpy()

    print(f"X_train feature matrix shape: {X_train.shape}", flush=True)
    print("Configuring Logistic Regression base estimator (C=2.5, balanced class weights)...", flush=True)
    base_lr = LogisticRegression(
        C=2.5,
        max_iter=350,
        solver="lbfgs",
        class_weight="balanced",
        random_state=42
    )
    print("Fitting Calibrated Classifier (Logistic Regression with 5-fold CV calibration)...", flush=True)
    calibrated_model_v2 = CalibratedClassifierCV(
        estimator=base_lr,
        method="sigmoid",
        cv=5
    )
    calibrated_model_v2.fit(X_train, y_train)

    # Evaluate V2 on Holdout Test Set (10,000 samples)
    v2_results = evaluate_model_performance(
        calibrated_model_v2,
        vectorizer_v2,
        test_df,
        model_name="TextLens Upgraded V2 (35K Features, 100K Dataset)"
    )
    results["models"]["upgraded"] = v2_results

    # Select models using validation data only; retain the test set for final evaluation.
    v1_val_results = evaluate_model_performance(v1_m, v1_v, val_df, model_name="TextLens Upgraded V1 Validation") if 'v1_m' in locals() else None
    v2_val_results = evaluate_model_performance(calibrated_model_v2, vectorizer_v2, val_df, model_name="TextLens Upgraded V2 Validation")
    v1_acc = v1_val_results.get("accuracy", 0.0) if v1_val_results else 0.0
    v2_acc = v2_val_results.get("accuracy", 0.0)
    print(f"\nValidation Model Comparison: V1 Accuracy = {v1_acc*100:.2f}% vs V2 Accuracy = {v2_acc*100:.2f}%", flush=True)

    winning_model = calibrated_model_v2 if v2_acc >= v1_acc else v1_m
    winning_vectorizer = vectorizer_v2 if v2_acc >= v1_acc else v1_v
    winning_name = "TextLens Upgraded V2" if v2_acc >= v1_acc else "TextLens Upgraded V1"
    print(f"Selected Winning Model: {winning_name}", flush=True)

    # Save winning model to models/trained_model/ and root
    os.makedirs("models/trained_model", exist_ok=True)
    with open("models/trained_model/upgraded_model.pkl", "wb") as f:
        pickle.dump(winning_model, f)
    with open("models/trained_model/vectorizer.pkl", "wb") as f:
        pickle.dump(winning_vectorizer, f)

    with open("model.pkl", "wb") as f:
        pickle.dump(winning_model, f)
    with open("vectorizer.pkl", "wb") as f:
        pickle.dump(winning_vectorizer, f)

    print("\nSaved best model and vectorizer to models/trained_model/ and root directory.", flush=True)

    # Save evaluation results JSON
    eval_json_path = "models/evaluation_results.json"
    with open(eval_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Save detailed evaluation markdown report
    eval_md_path = "dataset/reports/MODEL_EVALUATION.md"
    with open(eval_md_path, "w", encoding="utf-8") as f:
        f.write("# TextLens Model Evaluation & Benchmark Report\n\n")
        f.write(f"- **Evaluation Date**: {results['timestamp']}\n")
        f.write(f"- **Independent Holdout Test Set**: {len(test_df):,} samples\n")
        f.write(f"- **Validation Set Size**: {len(val_df):,} samples\n")
        f.write(f"- **Training Set Size**: {len(train_df):,} samples\n\n")

        f.write("## 1. Multi-Model Benchmark Comparison (10,000 Test Samples)\n\n")
        f.write("| Metric | Legacy Baseline (5K) | Upgraded V1 (25K) | Upgraded V2 (35K) | Net Gain vs Baseline |\n")
        f.write("| :--- | :---: | :---: | :---: | :---: |\n")

        b = results["models"].get("baseline", {})
        v1 = results["models"].get("upgraded_v1", {})
        v2 = results["models"].get("upgraded", {})

        b_acc = b.get("accuracy", 0.0) * 100
        v1_acc_pct = v1.get("accuracy", 0.0) * 100
        v2_acc_pct = v2.get("accuracy", 0.0) * 100
        f.write(f"| **Accuracy** | {b_acc:.2f}% | {v1_acc_pct:.2f}% | **{v2_acc_pct:.2f}%** | +{v2_acc_pct - b_acc:.2f}% |\n")

        b_f1 = b.get("f1_weighted", 0.0) * 100
        v1_f1_pct = v1.get("f1_weighted", 0.0) * 100
        v2_f1_pct = v2.get("f1_weighted", 0.0) * 100
        f.write(f"| **F1-Score (Weighted)** | {b_f1:.2f}% | {v1_f1_pct:.2f}% | **{v2_f1_pct:.2f}%** | +{v2_f1_pct - b_f1:.2f}% |\n")

        b_prec = b.get("precision_weighted", 0.0) * 100
        v1_prec_pct = v1.get("precision_weighted", 0.0) * 100
        v2_prec_pct = v2.get("precision_weighted", 0.0) * 100
        f.write(f"| **Precision (Weighted)** | {b_prec:.2f}% | {v1_prec_pct:.2f}% | **{v2_prec_pct:.2f}%** | +{v2_prec_pct - b_prec:.2f}% |\n")

        b_rec = b.get("recall_weighted", 0.0) * 100
        v1_rec_pct = v1.get("recall_weighted", 0.0) * 100
        v2_rec_pct = v2.get("recall_weighted", 0.0) * 100
        f.write(f"| **Recall (Weighted)** | {b_rec:.2f}% | {v1_rec_pct:.2f}% | **{v2_rec_pct:.2f}%** | +{v2_rec_pct - b_rec:.2f}% |\n")

        b_auc = b.get("roc_auc")
        v1_auc = v1.get("roc_auc")
        v2_auc = v2.get("roc_auc")
        f.write(f"| **ROC-AUC** | {b_auc if b_auc else 'N/A'} | {v1_auc if v1_auc else 'N/A'} | **{v2_auc if v2_auc else 'N/A'}** | — |\n\n")

        f.write("## 2. Confusion Matrix (Upgraded V2 Model on 10,000 Test Samples)\n\n")
        cm = v2.get("confusion_matrix", {})
        f.write(f"- True Human classified as Human (TN): **{cm.get('true_human_pred_human', 0):,}**\n")
        f.write(f"- True Human misclassified as AI (FP): **{cm.get('true_human_pred_ai', 0):,}**\n")
        f.write(f"- True AI misclassified as Human (FN): **{cm.get('true_ai_pred_human', 0):,}**\n")
        f.write(f"- True AI classified as AI (TP): **{cm.get('true_ai_pred_ai', 0):,}**\n\n")

        f.write("## 3. Genre Breakdown Performance (10,000 Test Samples)\n\n")
        f.write("| Genre | Samples | Accuracy | F1-Score |\n")
        f.write("| :--- | :---: | :---: | :---: |\n")
        for g, m in sorted(v2.get("genre_breakdown", {}).items(), key=lambda x: x[1]['samples'], reverse=True):
            f.write(f"| {g} | {m['samples']} | {m['accuracy']*100:.2f}% | {m['f1']*100:.2f}% |\n")

        f.write("\n## 4. LLM Generation Source Breakdown (10,000 Test Samples)\n\n")
        f.write("| Source LLM | Test Samples | Accuracy |\n")
        f.write("| :--- | :---: | :---: |\n")
        for s, m in sorted(v2.get("source_breakdown", {}).items(), key=lambda x: x[1]['samples'], reverse=True)[:25]:
            f.write(f"| `{s}` | {m['samples']} | {m['accuracy']*100:.2f}% |\n")

    print(f"Saved evaluation metrics to {eval_json_path} and {eval_md_path}", flush=True)
    return results


if __name__ == "__main__":
    train_and_evaluate_all()
