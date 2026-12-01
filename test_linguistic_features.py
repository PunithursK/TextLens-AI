"""
test_linguistic_features.py

Comprehensive test suite for LinguisticFeatureExtractor covering:
- Layer 2: Perplexity & Statistical Predictability
- Layer 3: Burstiness & Sentence Variation
- Layer 4: Stylometric Profiling & Fairness
- Layer 5: Writing Structure & Composition Analysis
- Evidence Sufficiency & Short Text Detection
- Edge Cases & Numerical Stability (Empty, Single Word, Whitespace, Punctuation-Only, NaNs)
- Machine Learning Vectorization (extract_feature_vector)
- Realistic AI vs Human vs Academic / ESL Samples
"""

import math
import time
import unittest
import numpy as np

from services.linguistic_features import LinguisticFeatureExtractor


class TestLinguisticFeatures(unittest.TestCase):

    def setUp(self):
        self.extractor = LinguisticFeatureExtractor()

        # Typical AI-generated text sample
        self.ai_text = (
            "Artificial intelligence has revolutionized numerous industries across the globe. "
            "Furthermore, machine learning models have enabled remarkable breakthroughs in healthcare diagnostics. "
            "In addition, automated algorithms have streamlined complex financial forecasting and risk management. "
            "Consequently, organizations are adopting these advanced technologies at an unprecedented pace. "
            "Overall, the integration of intelligent systems continues to transform modern society in profound and meaningful ways."
        )

        # Typical Human-written text sample
        self.human_text = (
            "I was thinking about how weird AI feels lately. Like, you type a prompt, boom! "
            "Five seconds later you get this neat little essay that sounds eerily like a textbook. "
            "Honestly? Sometimes it's awesome, but other times it feels kind of hollow and soulless. "
            "We used to write messy drafts with coffee stains on the desk. "
            "Now everybody just polishes everything until it gleams."
        )

        # Non-native English (ESL) / Academic sample
        self.academic_esl_text = (
            "In this study, we investigate the effect of temperature on solar cell efficiency. "
            "Solar cells are important devices for renewable energy conversion. "
            "The efficiency of solar cells decreases when temperature increases. "
            "Many researchers have studied this problem before. "
            "We measured the power output at different temperatures. "
            "As shown in table 1, the experimental results indicate that efficiency drops by five percent. "
            "Therefore, cooling systems are necessary for solar panels in hot climates."
        )

    # -----------------------------------------------------------------------
    # Basic Feature Extractor Contracts
    # -----------------------------------------------------------------------
    def test_feature_names_list(self):
        """Verify get_feature_names returns the fixed ordered list of 73 features."""
        names = self.extractor.get_feature_names()
        self.assertIsInstance(names, list)
        self.assertEqual(len(names), 73)
        self.assertTrue(all(isinstance(n, str) for n in names))

        # Check layer prefixes
        l2_names = [n for n in names if n.startswith("l2_")]
        l3_names = [n for n in names if n.startswith("l3_")]
        l4_names = [n for n in names if n.startswith("l4_")]
        l5_names = [n for n in names if n.startswith("l5_")]

        self.assertEqual(len(l2_names), 13)
        self.assertEqual(len(l3_names), 18)
        self.assertEqual(len(l4_names), 29)
        self.assertEqual(len(l5_names), 13)

    def test_extract_features_contract(self):
        """Verify extract_features returns a dict with all 73 features as finite floats."""
        feats = self.extractor.extract_features(self.ai_text)
        self.assertIsInstance(feats, dict)
        self.assertEqual(len(feats), 73)

        for name in self.extractor.get_feature_names():
            self.assertIn(name, feats)
            val = feats[name]
            self.assertIsInstance(val, float)
            self.assertFalse(math.isnan(val), f"Feature {name} returned NaN")
            self.assertFalse(math.isinf(val), f"Feature {name} returned Inf")

    def test_extract_feature_vector(self):
        """Verify extract_feature_vector returns a 1D float64 numpy array."""
        vec = self.extractor.extract_feature_vector(self.human_text)
        self.assertIsInstance(vec, np.ndarray)
        self.assertEqual(vec.shape, (73,))
        self.assertEqual(vec.dtype, np.float64)
        self.assertFalse(np.any(np.isnan(vec)))
        self.assertFalse(np.any(np.isinf(vec)))

        # Custom feature names subset
        custom_names = ["l3_sentence_length_mean", "l4_type_token_ratio", "l2_ngram_perplexity"]
        custom_vec = self.extractor.extract_feature_vector(self.human_text, feature_names=custom_names)
        self.assertEqual(custom_vec.shape, (3,))

    # -----------------------------------------------------------------------
    # Evidence Sufficiency & Short Text Check
    # -----------------------------------------------------------------------
    def test_evidence_sufficiency_empty(self):
        """Empty text should flag sufficient_evidence=False and recommend UNCERTAIN."""
        res = self.extractor.check_evidence_sufficiency("")
        self.assertFalse(res["sufficient_evidence"])
        self.assertEqual(res["recommended_verdict"], "UNCERTAIN")
        self.assertEqual(res["word_count"], 0)
        self.assertEqual(res["char_count"], 0)
        self.assertIsNotNone(res["warning"])

    def test_evidence_sufficiency_short_words(self):
        """Text with < 25 words should flag sufficient_evidence=False and recommend UNCERTAIN."""
        short_text = "This is a very short text with only ten words here."
        res = self.extractor.check_evidence_sufficiency(short_text)
        self.assertFalse(res["sufficient_evidence"])
        self.assertEqual(res["recommended_verdict"], "UNCERTAIN")
        self.assertLess(res["word_count"], 25)
        self.assertIn("minimum required: 25 words", res["warning"])

    def test_evidence_sufficiency_short_chars(self):
        """Text with >= 25 tiny words but < 150 chars should flag insufficient."""
        tiny_words = "a b c d e f g h i j k l m n o p q r s t u v w x y z aa bb cc"
        res = self.extractor.check_evidence_sufficiency(tiny_words)
        self.assertFalse(res["sufficient_evidence"])
        self.assertEqual(res["recommended_verdict"], "UNCERTAIN")

    def test_evidence_sufficiency_valid(self):
        """Normal length text should pass evidence sufficiency."""
        res = self.extractor.check_evidence_sufficiency(self.ai_text)
        self.assertTrue(res["sufficient_evidence"])
        self.assertIsNone(res["recommended_verdict"])
        self.assertIsNone(res["warning"])
        self.assertGreaterEqual(res["word_count"], 25)
        self.assertGreaterEqual(res["char_count"], 150)

    # -----------------------------------------------------------------------
    # Edge Cases & Numerical Stability
    # -----------------------------------------------------------------------
    def test_empty_string_stability(self):
        """Empty string should produce finite all-zero feature vector without exceptions."""
        feats = self.extractor.extract_features("")
        self.assertEqual(len(feats), 73)
        for k, v in feats.items():
            self.assertEqual(v, 0.0)

    def test_whitespace_string_stability(self):
        """Whitespace only string should produce finite all-zero feature vector."""
        feats = self.extractor.extract_features("   \n\t  \r\n   ")
        self.assertEqual(len(feats), 73)
        for k, v in feats.items():
            self.assertEqual(v, 0.0)

    def test_single_word_stability(self):
        """Single word input should calculate safely without zero division."""
        feats = self.extractor.extract_features("Revolution")
        self.assertEqual(feats["l5_word_count"], 1.0)
        self.assertEqual(feats["l4_type_token_ratio"], 1.0)
        self.assertEqual(feats["l3_sentence_length_cv"], 0.0)
        for k, v in feats.items():
            self.assertFalse(math.isnan(v))
            self.assertFalse(math.isinf(v))

    def test_punctuation_only_stability(self):
        """Punctuation only input should not crash."""
        feats = self.extractor.extract_features("... ??? !!! --- ;;; ,,, :::: \"\"\" ''")
        for k, v in feats.items():
            self.assertFalse(math.isnan(v))
            self.assertFalse(math.isinf(v))

    def test_repetitive_words_stability(self):
        """Repetitive words input (zero variance) should calculate safely."""
        text = "the " * 50
        feats = self.extractor.extract_features(text)
        self.assertEqual(feats["l4_type_token_ratio"], 1.0 / 50.0)
        for k, v in feats.items():
            self.assertFalse(math.isnan(v))
            self.assertFalse(math.isinf(v))

    # -----------------------------------------------------------------------
    # Layer 2 — Perplexity & Statistical Predictability
    # -----------------------------------------------------------------------
    def test_layer2_perplexity_metrics(self):
        """Check Layer 2 perplexity metrics on AI sample."""
        feats = self.extractor.extract_features(self.ai_text)
        self.assertGreater(feats["l2_ngram_cross_entropy"], 0.0)
        self.assertGreater(feats["l2_ngram_perplexity"], 1.0)
        self.assertGreater(feats["l2_sent_perplexity_mean"], 1.0)

        # Probability distribution buckets should sum to approximately 1.0
        p_high = feats["l2_predictability_high_prob_ratio"]
        p_med = feats["l2_predictability_med_prob_ratio"]
        p_low = feats["l2_predictability_low_prob_ratio"]
        self.assertAlmostEqual(p_high + p_med + p_low, 1.0, places=4)

    # -----------------------------------------------------------------------
    # Layer 3 — Burstiness & Sentence Variation
    # -----------------------------------------------------------------------
    def test_layer3_burstiness_contrast(self):
        """
        Verify that Human text has higher sentence length CV (burstiness)
        than uniform AI generated text.
        """
        ai_feats = self.extractor.extract_features(self.ai_text)
        human_feats = self.extractor.extract_features(self.human_text)

        ai_cv = ai_feats["l3_sentence_length_cv"]
        human_cv = human_feats["l3_sentence_length_cv"]

        # Human text exhibits punchy variation (e.g. 1-word question "Honestly?")
        self.assertGreater(human_cv, ai_cv, "Human CV should exceed AI CV")

        # Structural regularity score should be higher for uniform AI text
        self.assertGreater(
            ai_feats["l3_structural_regularity_score"],
            human_feats["l3_structural_regularity_score"],
            "AI structural regularity should exceed human"
        )

    # -----------------------------------------------------------------------
    # Layer 4 — Stylometric Profiling & Fairness Safeguards
    # -----------------------------------------------------------------------
    def test_layer4_stylometrics(self):
        """Verify Layer 4 vocabulary diversity and function word calculations."""
        feats = self.extractor.extract_features(self.human_text)

        self.assertGreater(feats["l4_type_token_ratio"], 0.0)
        self.assertLessEqual(feats["l4_type_token_ratio"], 1.0)
        self.assertGreater(feats["l4_root_ttr"], 0.0)
        self.assertGreater(feats["l4_hapax_legomena_ratio"], 0.0)
        self.assertGreater(feats["l4_stop_word_frequency"], 0.0)
        self.assertGreater(feats["l4_lexical_entropy"], 0.0)
        self.assertGreater(feats["l4_avg_word_length"], 2.0)
        self.assertGreater(feats["l4_syllables_per_word_mean"], 1.0)

    def test_layer4_fairness_adjustment(self):
        """
        Verify that academic/scientific writing triggers fairness safeguards
        so that formulaic structure is not penalized as AI.
        """
        acad_feats = self.extractor.extract_features(self.academic_esl_text)
        self.assertGreater(acad_feats["l4_academic_formulaic_density"], 0.0)
        self.assertGreater(acad_feats["l4_fairness_penalty_adjustment"], 0.0)

    # -----------------------------------------------------------------------
    # Layer 5 — Writing Structure & Composition Analysis
    # -----------------------------------------------------------------------
    def test_layer5_composition_ai_transitions(self):
        """Verify that AI text exhibits high formulaic transition marker density."""
        ai_feats = self.extractor.extract_features(self.ai_text)
        human_feats = self.extractor.extract_features(self.human_text)

        self.assertGreater(
            ai_feats["l5_transition_word_density"],
            human_feats["l5_transition_word_density"],
            "AI text should have higher formulaic transition density"
        )
        self.assertGreater(ai_feats["l5_transition_sentence_ratio"], 0.5)

    def test_layer5_repeated_openings(self):
        """Verify repeated sentence openings detection."""
        repetitive_text = (
            "The model processes data accurately. "
            "The system evaluates results carefully. "
            "The framework implements detection robustly."
        )
        feats = self.extractor.extract_features(repetitive_text)
        self.assertEqual(feats["l5_repeated_sentence_openings_ratio"], 1.0)
        self.assertEqual(feats["l5_max_consecutive_same_opening"], 3.0)

    # -----------------------------------------------------------------------
    # Layer Partitioning & Feature Summary
    # -----------------------------------------------------------------------
    def test_extract_layered_features(self):
        """Verify extract_layered_features partitions features correctly."""
        layered = self.extractor.extract_layered_features(self.ai_text)
        self.assertIn("layer2_perplexity", layered)
        self.assertIn("layer3_burstiness", layered)
        self.assertIn("layer4_stylometry", layered)
        self.assertIn("layer5_composition", layered)
        self.assertIn("sufficiency", layered)

        self.assertEqual(len(layered["layer2_perplexity"]), 13)
        self.assertEqual(len(layered["layer3_burstiness"]), 18)
        self.assertEqual(len(layered["layer4_stylometry"]), 29)
        self.assertEqual(len(layered["layer5_composition"]), 13)

    def test_get_feature_summary(self):
        """Verify get_feature_summary returns interpretable high-level verdict."""
        summary = self.extractor.get_feature_summary(self.human_text)
        self.assertIn("sufficiency", summary)
        self.assertIn("key_metrics", summary)
        self.assertIn("interpretations", summary)
        self.assertTrue(summary["sufficiency"]["sufficient_evidence"])

    # -----------------------------------------------------------------------
    # Performance & Latency Benchmark
    # -----------------------------------------------------------------------
    def test_extraction_latency(self):
        """Verify feature extraction completes in < 15ms for typical documents."""
        # Warmup
        self.extractor.extract_features(self.ai_text)

        t0 = time.perf_counter()
        for _ in range(50):
            self.extractor.extract_features(self.ai_text)
        elapsed = (time.perf_counter() - t0) / 50.0

        # Average latency per document should be well under 15ms
        self.assertLess(elapsed, 0.015, f"Extraction too slow: {elapsed*1000:.2f} ms")


if __name__ == "__main__":
    unittest.main()
