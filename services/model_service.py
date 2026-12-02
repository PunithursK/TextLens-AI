"""
Model Service for TextLens AI Text Detector.
Provides centralized, high-performance local inference for:
1. Advanced Multi-Layer Ensemble (V3, 74 features across 5 analytical layers)
2. Upgraded Calibrated NLP Classifier (35K Sublinear TF-IDF)
3. Fine-tuned Transformer models (DistilRoBERTa)
4. Legacy Baseline (5K) with automatic graceful fallback.

Ensures models are loaded once into memory on startup.
"""

import os
import re
import pickle
import json
import logging
import warnings
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from services.linguistic_features import LinguisticFeatureExtractor

warnings.filterwarnings("ignore")
logger = logging.getLogger("ModelService")

# PyTorch and Transformers
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False


def clean_inference_text(text: str) -> str:
    """Preprocesses text for vectorizer inference while keeping essential tokens."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[\r\t\f\v]', ' ', text)
    text = re.sub(r'[^a-zA-Z0-9\s.,!?\'"-]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


class ModelService:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ModelService, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, models_dir: str = "models"):
        if getattr(self, '_initialized', False):
            return

        if not os.path.isabs(models_dir):
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            models_dir = os.path.join(project_root, models_dir)
        self.models_dir = os.path.abspath(models_dir)
        self.device = "cuda" if (TRANSFORMERS_AVAILABLE and torch.cuda.is_available()) else "cpu"
        
        self.active_model_type = "ensemble" # "ensemble", "upgraded", "transformer", or "baseline"
        
        # Advanced Multi-Layer Ensemble (V3, 74 features)
        self.ensemble_model = None
        self.ensemble_scaler = None
        self.ensemble_feature_names: List[str] = []
        self.ensemble_metadata: Dict[str, Any] = {}
        self.linguistic_extractor = LinguisticFeatureExtractor()

        # Upgraded Calibrated NLP Model (Layer 1 Signal)
        self.upgraded_model = None
        self.upgraded_vectorizer = None
        
        # Transformer Model
        self.transformer_model = None
        self.transformer_tokenizer = None
        
        # Baseline Model (Legacy fallback)
        self.baseline_model = None
        self.baseline_vectorizer = None

        # Evaluation metrics cache
        self.evaluation_metadata = {}

        self.load_models()
        self._initialized = True

    def load_models(self):
        """Loads available local models and evaluation metrics."""
        # 1. Load Advanced Multi-Layer Ensemble (V3)
        ensemble_model_path = os.path.join(self.models_dir, "trained_model", "ensemble_model.pkl")
        ensemble_scaler_path = os.path.join(self.models_dir, "trained_model", "ensemble_scaler.pkl")
        ensemble_names_path = os.path.join(self.models_dir, "trained_model", "ensemble_feature_names.json")
        ensemble_meta_path = os.path.join(self.models_dir, "trained_model", "ensemble_metadata.json")

        if os.path.exists(ensemble_model_path) and os.path.exists(ensemble_scaler_path):
            try:
                with open(ensemble_model_path, "rb") as f:
                    self.ensemble_model = pickle.load(f)
                with open(ensemble_scaler_path, "rb") as f:
                    self.ensemble_scaler = pickle.load(f)
                if os.path.exists(ensemble_names_path):
                    with open(ensemble_names_path, "r", encoding="utf-8") as f:
                        self.ensemble_feature_names = json.load(f)
                if os.path.exists(ensemble_meta_path):
                    with open(ensemble_meta_path, "r", encoding="utf-8") as f:
                        self.ensemble_metadata = json.load(f)
                self.active_model_type = "ensemble"
                logger.info("Loaded TextLens Advanced Multi-Layer Ensemble (V3) with 74 features")
            except Exception as e:
                logger.warning(f"Failed loading ensemble model: {e}")

        # 2. Load Upgraded NLP Model (Layer 1 Classifier)
        upgraded_model_path = os.path.join(self.models_dir, "trained_model", "upgraded_model.pkl")
        upgraded_vec_path = os.path.join(self.models_dir, "trained_model", "vectorizer.pkl")

        if os.path.exists(upgraded_model_path) and os.path.exists(upgraded_vec_path):
            try:
                with open(upgraded_model_path, "rb") as f:
                    self.upgraded_model = pickle.load(f)
                with open(upgraded_vec_path, "rb") as f:
                    self.upgraded_vectorizer = pickle.load(f)
                logger.info(f"Loaded Upgraded Calibrated NLP Model from {upgraded_model_path}")
            except Exception as e:
                logger.warning(f"Failed loading upgraded model: {e}")

        # 3. Load Baseline Model
        baseline_model_path = os.path.join(self.models_dir, "baseline", "model.pkl")
        baseline_vec_path = os.path.join(self.models_dir, "baseline", "vectorizer.pkl")
        
        if not os.path.exists(baseline_model_path):
            # Fallback to root model.pkl
            root_model = os.path.join(os.path.dirname(__file__), "..", "model.pkl")
            root_vec = os.path.join(os.path.dirname(__file__), "..", "vectorizer.pkl")
            if os.path.exists(root_model) and os.path.exists(root_vec):
                baseline_model_path = root_model
                baseline_vec_path = root_vec

        if os.path.exists(baseline_model_path) and os.path.exists(baseline_vec_path):
            try:
                with open(baseline_model_path, "rb") as f:
                    self.baseline_model = pickle.load(f)
                with open(baseline_vec_path, "rb") as f:
                    self.baseline_vectorizer = pickle.load(f)
                logger.info(f"Loaded Baseline Model from {baseline_model_path}")
            except Exception as e:
                logger.warning(f"Failed loading baseline model: {e}")

        # 4. Load Transformer Model if present
        transformer_dir = os.path.join(self.models_dir, "trained_model", "transformer")
        if TRANSFORMERS_AVAILABLE and os.path.exists(transformer_dir) and os.path.exists(os.path.join(transformer_dir, "config.json")):
            try:
                self.transformer_tokenizer = AutoTokenizer.from_pretrained(transformer_dir)
                self.transformer_model = AutoModelForSequenceClassification.from_pretrained(transformer_dir)
                self.transformer_model.to(self.device)
                self.transformer_model.eval()
                logger.info(f"Loaded Transformer Model ({self.device}) from {transformer_dir}")
                # Transformer only overrides if explicitly set or no ensemble
                if self.ensemble_model is None:
                    self.active_model_type = "transformer"
            except Exception as e:
                logger.info(f"Transformer model not loaded: {e}")

        # 5. Set active model type fallback if ensemble is not loaded
        if self.ensemble_model is None:
            if self.upgraded_model is not None:
                self.active_model_type = "upgraded"
            elif self.baseline_model is not None:
                self.active_model_type = "baseline"

        # 6. Load Evaluation Results
        eval_path = os.path.join(self.models_dir, "evaluation_results.json")
        if os.path.exists(eval_path):
            try:
                with open(eval_path, "r", encoding="utf-8") as f:
                    self.evaluation_metadata = json.load(f)
            except Exception:
                self.evaluation_metadata = {}

    def predict_passage_proba(self, text: str) -> Dict[str, float]:
        """
        Returns calibrated prediction probabilities for a single passage:
        {"ai_probability": float, "human_probability": float}
        """
        results = self.predict_batch_proba([text])
        return results[0] if results else {"ai_probability": 0.5, "human_probability": 0.5}

    def predict_batch_proba(self, texts: List[str]) -> List[Dict[str, float]]:
        """
        High-performance batched inference across multiple text passages.
        Executes calibrated Multi-Layer Ensemble (V3, 74 features across 5 analytical layers).
        Maintains safe, robust fallback to Upgraded NLP or Baseline model.
        """
        if not texts:
            return []

        # 1. Advanced Multi-Layer Ensemble Inference (V3)
        if self.active_model_type == "ensemble" and self.ensemble_model is not None and self.ensemble_scaler is not None:
            try:
                l1_model = self.upgraded_model if self.upgraded_model is not None else self.baseline_model
                l1_vec = self.upgraded_vectorizer if self.upgraded_vectorizer is not None else self.baseline_vectorizer

                if l1_model is not None and l1_vec is not None:
                    # Step 1: Compute Layer 1 probability signal
                    cleaned_texts = [clean_inference_text(t) for t in texts]
                    l1_tfidf = l1_vec.transform(cleaned_texts)
                    if hasattr(l1_model, "predict_proba"):
                        l1_probs = l1_model.predict_proba(l1_tfidf)[:, [1]].astype(np.float64)
                    else:
                        l1_preds = l1_model.predict(l1_tfidf).astype(np.float64).reshape(-1, 1)
                        l1_probs = l1_preds

                    # Step 2: Extract 73 continuous linguistic features for each text
                    feat_vectors = [self.linguistic_extractor.extract_feature_vector(t) for t in texts]
                    X_ling = np.array(feat_vectors, dtype=np.float64)
                    X_ling = np.nan_to_num(X_ling, nan=0.0, posinf=1e6, neginf=-1e6)

                    # Step 3: Standardize linguistic features using trained scaler
                    X_ling_scaled = self.ensemble_scaler.transform(X_ling)

                    # Step 4: Concatenate Layer 1 probability with scaled linguistic features -> (N, 74)
                    X_ensemble = np.hstack([l1_probs, X_ling_scaled])

                    # Step 5: Predict calibrated ensemble probabilities
                    ens_probs = self.ensemble_model.predict_proba(X_ensemble)

                    # Step 6: Return calibrated probabilities
                    output = []
                    for p in ens_probs:
                        human_p = float(p[0])
                        ai_p = float(p[1])
                        output.append({
                            "ai_probability": round(ai_p, 4),
                            "human_probability": round(human_p, 4)
                        })
                    return output
            except Exception as e:
                logger.warning(f"Ensemble inference error: {e}. Falling back to Upgraded NLP model.")

        # 2. Transformer Inference (if configured)
        if self.active_model_type == "transformer" and self.transformer_model is not None:
            try:
                encoded = self.transformer_tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                ).to(self.device)

                with torch.no_grad():
                    logits = self.transformer_model(**encoded).logits
                    probs = torch.softmax(logits, dim=-1).cpu().numpy()

                output = []
                for p in probs:
                    human_p = float(p[0])
                    ai_p = float(p[1])
                    output.append({
                        "ai_probability": round(ai_p, 4),
                        "human_probability": round(human_p, 4)
                    })
                return output
            except Exception as e:
                logger.warning(f"Transformer inference error: {e}. Falling back to Upgraded NLP model.")

        # 3. Upgraded Calibrated NLP Model Inference (Fallback)
        model = self.upgraded_model if self.upgraded_model is not None else self.baseline_model
        vectorizer = self.upgraded_vectorizer if self.upgraded_vectorizer is not None else self.baseline_vectorizer

        if model is None or vectorizer is None:
            # Absolute fallback if no model file loaded
            return [{"ai_probability": 0.5, "human_probability": 0.5} for _ in texts]

        cleaned_texts = [clean_inference_text(t) for t in texts]
        vectors = vectorizer.transform(cleaned_texts)

        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(vectors)
            output = []
            for p in probs:
                # Class 0: Human, Class 1: AI
                human_p = float(p[0])
                ai_p = float(p[1])
                output.append({
                    "ai_probability": round(ai_p, 4),
                    "human_probability": round(human_p, 4)
                })
            return output
        else:
            preds = model.predict(vectors)
            return [
                {"ai_probability": 1.0 if pr == 1 else 0.0, "human_probability": 0.0 if pr == 1 else 1.0}
                for pr in preds
            ]

    def get_model_info(self) -> Dict[str, Any]:
        """Returns metadata about the active model and evaluation results."""
        has_ensemble = self.ensemble_model is not None
        has_upgraded = self.upgraded_model is not None
        has_transformer = self.transformer_model is not None
        has_baseline = self.baseline_model is not None

        active_name = "TextLens Calibrated NLP Classifier"
        active_type = self.active_model_type

        if has_ensemble and self.active_model_type == "ensemble":
            active_name = "TextLens Advanced Multi-Layer Ensemble (V3)"
            active_type = "ensemble"
        elif self.active_model_type == "transformer" and has_transformer:
            active_name = "TextLens Fine-Tuned Transformer (DistilRoBERTa)"
            active_type = "transformer"
        elif not has_upgraded and has_baseline:
            active_name = "TextLens Baseline TF-IDF (Legacy 5K)"
            active_type = "baseline"

        vocab_size = len(self.upgraded_vectorizer.vocabulary_) if (self.upgraded_vectorizer and hasattr(self.upgraded_vectorizer, "vocabulary_")) else 5000

        return {
            "active_model_name": active_name,
            "active_model_type": active_type,
            "device": self.device,
            "has_ensemble": has_ensemble,
            "has_upgraded": has_upgraded,
            "has_transformer": has_transformer,
            "has_baseline": has_baseline,
            "num_features": 74 if has_ensemble else vocab_size,
            "feature_dimension": "74 features across 5 analytical layers (Learned NLP, Perplexity, Burstiness, Stylometry, Composition)",
            "vocab_size": vocab_size,
            "evaluation_results": self.evaluation_metadata,
            "ensemble_metadata": self.ensemble_metadata
        }
