# Model Methodology

## Feature Extraction

Layer 1 uses a TF-IDF vectorizer with a 35,000-feature limit, unigram/bigram n-grams, sublinear term frequency, and a sigmoid-calibrated Logistic Regression model.

The remaining 73 features include perplexity proxies, predictability ratios, sentence and paragraph variation, stylometric distributions, and structural composition features.

The ensemble consumes one Layer 1 probability plus the 73 linguistic features, for 74 inputs. Linguistic features are standardized with a training-fitted `StandardScaler`.

## Training and Evaluation

The dataset pipeline creates stratified 80/10/10 train, validation, and test splits. Final model selection is based on validation performance, while the test set is reserved for final reporting.

`ensemble_metadata.json` and `evaluation_results.json` contain the serialized model metadata and independently measured test results. Do not represent demo UI labels or training values as independent test evidence.

## Persistence and Inference

Inference loads:

- `models/trained_model/ensemble_model.pkl`
- `models/trained_model/ensemble_scaler.pkl`
- `models/trained_model/ensemble_feature_names.json`
- `models/trained_model/ensemble_metadata.json`
- `models/trained_model/upgraded_model.pkl`
- `models/trained_model/vectorizer.pkl`

The ensemble runs first, with upgraded TF-IDF and legacy baseline fallbacks if artifact loading or inference fails.
