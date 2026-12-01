"""
services/linguistic_features.py

Comprehensive Multi-Layer Linguistic, Stylometric, Perplexity, and Composition
Feature Extraction Engine for TextLens.

Inspired by multi-layer statistical AI detection research and modern stylometric methodology.

Layers Implemented:
- Layer 2: Perplexity & Statistical Predictability (N-gram cross-entropy, sentence
           perplexity distribution, token probability buckets).
- Layer 3: Burstiness & Sentence Variation (Sentence length variance/CV, paragraph
           variation, clause indicators, uniform rhythm/structural regularity).
- Layer 4: Stylometric Profiling (TTR, Guiraud, Hapax Legomena, function words,
           punctuation patterns, lexical entropy, Yule's K, fairness safeguards).
- Layer 5: Writing Structure & Composition Analysis (Repeated openings, transition
           density, hallmark phrases, paragraph hierarchy & cohesion).
- Evidence Sufficiency: Robust short-text checks (< 25 words or < 150 chars).

All calculations are numerically stable, safe against divide-by-zero, empty inputs,
and non-finite outputs.
"""

import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Lexical & Syntactic Dictionaries
# ---------------------------------------------------------------------------

STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
    "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
    "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
    "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
    "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
    "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
    "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
    "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
    "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
    "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
    "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
    "they've", "this", "those", "through", "to", "too", "under", "until", "up",
    "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
    "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
    "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
    "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves"
}

PRONOUNS: Set[str] = {
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves", "he", "him", "his",
    "himself", "she", "her", "hers", "herself", "it", "its", "itself", "they",
    "them", "their", "theirs", "themselves", "who", "whom", "whose", "which",
    "what", "this", "that", "these", "those"
}

FIRST_PERSON_PRONOUNS: Set[str] = {
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"
}

PREPOSITIONS: Set[str] = {
    "about", "above", "across", "after", "against", "along", "amid", "among",
    "around", "at", "before", "behind", "below", "beneath", "beside", "between",
    "beyond", "by", "concerning", "despite", "down", "during", "except", "for",
    "from", "in", "inside", "into", "like", "near", "of", "off", "on", "onto",
    "out", "outside", "over", "past", "regarding", "since", "through",
    "throughout", "to", "toward", "towards", "under", "underneath", "until",
    "unto", "up", "upon", "with", "within", "without"
}

CONJUNCTIONS: Set[str] = {
    "and", "but", "or", "nor", "for", "yet", "so", "although", "because",
    "since", "unless", "while", "whereas", "whether", "as", "if", "though",
    "even though", "provided", "lest", "once"
}

DETERMINERS: Set[str] = {
    "the", "a", "an", "this", "that", "these", "those", "my", "your", "his",
    "her", "its", "our", "their", "all", "both", "half", "either", "neither",
    "each", "every", "other", "another", "such", "what", "rather", "quite"
}

AUXILIARY_VERBS: Set[str] = {
    "is", "am", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "having", "do", "does", "did", "doing", "can", "could", "shall",
    "should", "will", "would", "may", "might", "must"
}

CLAUSE_INDICATORS: Set[str] = {
    "because", "although", "since", "while", "whereas", "which", "that", "if",
    "unless", "whenever", "wherever", "whether", "after", "before", "even though",
    "provided that", "in order that", "as long as", "so that", "though", "even if",
    "in case", "as though", "as if"
}

# Formulaic transition words/phrases heavily favored in synthetic text
FORMULAIC_TRANSITIONS: List[str] = [
    "furthermore", "moreover", "in conclusion", "additionally", "on the other hand",
    "consequently", "nevertheless", "nonetheless", "therefore", "in summary",
    "to summarize", "first and foremost", "it is important to note",
    "it is worth noting", "in order to", "as a matter of fact", "on the contrary",
    "in contrast", "as a result", "for instance", "for example", "subsequently",
    "hence", "in addition", "notably", "significantly", "ultimately", "overall",
    "specifically", "in particular", "conversely", "meanwhile", "thus",
    "accordingly", "to conclude", "in essence", "by contrast", "that being said",
    "to begin with", "firstly", "secondly", "thirdly", "lastly", "finally"
]

# Hallmark phrases and cliché hedges characteristic of LLM generated output
HALLMARK_PHRASES: List[str] = [
    "it is important to note", "it is worth noting", "delve into", "delves into",
    "delving into", "testament to", "rich tapestry", "tapestry of", "pivotal role",
    "beacon of", "crucial role", "vital role", "in today's world", "in the digital age",
    "a myriad of", "ever-evolving", "fosters a", "sheds light on",
    "plays a crucial role", "seamlessly blends", "vibrant tapestry",
    "it goes without saying", "serves as a testament", "delve deeper",
    "paramount importance", "realm of", "game-changer", "beacon of hope",
    "multifaceted", "underpinning", "in summary, it is clear", "stands as a testament"
]

# Academic and technical phraseology (used for fairness safeguards)
ACADEMIC_PHRASES: List[str] = [
    "et al.", "in this paper", "in this study", "we propose", "we present",
    "we demonstrate", "experimental results", "as shown in figure",
    "as shown in table", "in accordance with", "the results indicate",
    "the findings suggest", "statistically significant", "methodology",
    "previous studies", "prior work", "future work", "literature review",
    "empirical evidence", "data analysis", "our framework", "the proposed method",
    "standard deviation", "confidence interval", "hypothesis", "theoretical framework"
]


# ---------------------------------------------------------------------------
# Calibrated Statistical N-Gram Reference Model
# ---------------------------------------------------------------------------
# Calibrated unigram log2 frequencies from standard reference corpora (~1,000 words).
# Typical scale: -3.5 (most common, e.g. "the") to -14.0 (rank ~1000).
TOP_UNIGRAM_LOG_PROBS: Dict[str, float] = {
    "the": -3.52, "be": -4.01, "to": -4.21, "of": -4.24, "and": -4.31,
    "a": -4.54, "in": -4.72, "that": -5.11, "have": -5.18, "i": -5.22,
    "it": -5.31, "for": -5.45, "not": -5.55, "on": -5.62, "with": -5.71,
    "he": -5.78, "as": -5.84, "you": -5.92, "do": -6.01, "at": -6.09,
    "this": -6.15, "but": -6.21, "his": -6.29, "by": -6.35, "from": -6.42,
    "they": -6.48, "we": -6.55, "say": -6.61, "her": -6.68, "she": -6.74,
    "or": -6.81, "an": -6.87, "will": -6.93, "my": -7.01, "one": -7.08,
    "all": -7.14, "would": -7.21, "there": -7.27, "their": -7.34, "what": -7.41,
    "so": -7.48, "up": -7.54, "out": -7.61, "if": -7.68, "about": -7.74,
    "who": -7.81, "get": -7.88, "which": -7.95, "go": -8.01, "me": -8.08,
    "when": -8.14, "make": -8.21, "can": -8.27, "like": -8.34, "time": -8.41,
    "no": -8.47, "just": -8.54, "him": -8.61, "know": -8.68, "take": -8.74,
    "people": -8.81, "into": -8.87, "year": -8.94, "your": -9.01, "good": -9.08,
    "some": -9.14, "could": -9.21, "them": -9.28, "see": -9.34, "other": -9.41,
    "than": -9.48, "then": -9.54, "now": -9.61, "look": -9.68, "only": -9.74,
    "come": -9.81, "its": -9.87, "over": -9.94, "think": -10.01, "also": -10.07,
    "back": -10.14, "after": -10.21, "use": -10.28, "two": -10.34, "how": -10.41,
    "our": -10.47, "work": -10.54, "first": -10.61, "well": -10.68, "way": -10.74,
    "even": -10.81, "new": -10.88, "want": -10.94, "because": -11.01, "any": -11.07,
    "these": -11.14, "give": -11.21, "day": -11.28, "most": -11.34, "us": -11.41,
    "is": -4.85, "are": -5.42, "was": -5.33, "were": -6.12, "been": -6.38,
    "has": -5.89, "had": -6.05, "more": -6.52, "system": -9.15, "model": -9.25,
    "data": -9.10, "text": -9.35, "language": -9.40, "learning": -9.50,
    "artificial": -10.50, "intelligence": -10.45, "machine": -9.80, "neural": -10.80,
    "information": -9.60, "results": -9.30, "method": -9.45, "analysis": -9.70,
    "important": -9.65, "study": -9.55, "based": -9.35, "used": -8.95,
    "such": -7.85, "different": -9.20, "process": -9.65, "development": -9.85,
    "world": -8.90, "technology": -9.75, "research": -9.40, "provide": -9.80,
    "order": -9.20, "social": -9.60, "human": -9.50, "high": -9.35, "both": -8.65,
    "between": -8.10, "life": -8.95, "power": -9.70, "through": -8.20, "each": -8.75,
    "under": -8.60, "great": -9.15, "same": -8.65, "another": -9.10, "number": -9.15,
    "while": -8.90, "found": -9.40, "part": -8.95, "small": -9.60, "every": -9.30,
    "place": -9.20, "long": -9.25, "help": -9.35, "own": -9.10, "might": -9.15,
    "problem": -9.45, "against": -8.95, "become": -9.50, "always": -9.40,
    "show": -9.45, "large": -9.50, "often": -9.55, "together": -9.70, "ask": -9.65,
    "group": -9.35, "public": -9.80, "follow": -9.75, "during": -9.15, "without": -9.20,
    "point": -9.40, "form": -9.50, "change": -9.60, "keep": -9.65, "start": -9.75,
    "several": -9.85, "few": -9.10, "state": -9.45, "never": -9.30, "last": -9.20,
    "hand": -9.35, "case": -9.40, "city": -9.80, "center": -9.90, "side": -9.85
}

# High-frequency English collocations & transitions with conditional log2 probs
COMMON_BIGRAM_LOG_PROBS: Dict[Tuple[str, str], float] = {
    ("in", "the"): -1.35, ("of", "the"): -1.15, ("to", "the"): -1.85,
    ("on", "the"): -1.75, ("for", "the"): -1.90, ("at", "the"): -1.95,
    ("by", "the"): -2.10, ("from", "the"): -2.05, ("with", "the"): -2.15,
    ("that", "the"): -2.40, ("it", "is"): -1.60, ("there", "is"): -2.10,
    ("there", "are"): -2.15, ("as", "a"): -1.80, ("is", "a"): -1.85,
    ("was", "a"): -1.95, ("to", "be"): -1.50, ("will", "be"): -1.85,
    ("can", "be"): -1.90, ("should", "be"): -2.10, ("could", "be"): -2.25,
    ("would", "be"): -2.05, ("has", "been"): -1.95, ("have", "been"): -1.90,
    ("had", "been"): -2.20, ("one", "of"): -1.70, ("part", "of"): -2.10,
    ("such", "as"): -1.65, ("due", "to"): -1.85, ("in", "order"): -2.20,
    ("order", "to"): -1.20, ("based", "on"): -1.75, ("as", "well"): -2.00,
    ("well", "as"): -1.25, ("more", "than"): -2.10, ("out", "of"): -2.00,
    ("into", "the"): -1.65, ("over", "the"): -2.15, ("all", "the"): -2.30,
    ("some", "of"): -2.25, ("most", "of"): -2.35, ("this", "is"): -2.10,
    ("which", "is"): -2.20, ("associated", "with"): -2.10, ("artificial", "intelligence"): -1.30,
    ("machine", "learning"): -1.40, ("neural", "network"): -1.50, ("neural", "networks"): -1.45,
    ("deep", "learning"): -1.60, ("furthermore,", "the"): -2.50, ("moreover,", "the"): -2.50,
    ("in", "addition"): -1.90, ("on", "the"): -1.75, ("other", "hand"): -1.20,
    ("in", "conclusion"): -2.10, ("as", "shown"): -2.20, ("shown", "in"): -1.40,
    ("it", "can"): -2.40, ("we", "can"): -2.45, ("they", "are"): -2.20,
    ("we", "have"): -2.30, ("you", "can"): -2.10, ("it", "was"): -2.00,
    ("he", "was"): -2.10, ("she", "was"): -2.10, ("they", "were"): -2.25,
    ("do", "not"): -1.80, ("does", "not"): -1.85, ("did", "not"): -1.90,
    ("is", "not"): -1.95, ("are", "not"): -2.10, ("will", "not"): -2.15
}


# ---------------------------------------------------------------------------
# Numerical Safety & Helper Functions
# ---------------------------------------------------------------------------

def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, protecting against division by zero and NaNs."""
    try:
        if denominator is None or abs(denominator) < 1e-12:
            return float(default)
        result = numerator / denominator
        if math.isnan(result) or math.isinf(result):
            return float(default)
        return float(result)
    except Exception:
        return float(default)


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Ensures a float is finite and safe."""
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except Exception:
        return default


def _count_syllables(word: str) -> int:
    """Heuristic English syllable counter."""
    w = word.lower().strip()
    if not w or not w.isalpha():
        return 1
    if len(w) <= 3:
        return 1
    # Strip silent e/ed/es endings
    w = re.sub(r'(?:[^laeiouy]|ed|es|e)$', '', w)
    w = re.sub(r'^y', '', w)
    matches = re.findall(r'[aeiouy]{1,2}', w)
    return max(1, len(matches))


def _clean_word(token: str) -> str:
    """Extracts alphabetic lowercase word from raw token."""
    return re.sub(r'[^a-zA-Z]', '', token).lower()


# ---------------------------------------------------------------------------
# LinguisticFeatureExtractor
# ---------------------------------------------------------------------------

class LinguisticFeatureExtractor:
    """
    Comprehensive multi-layer linguistic, stylometric, perplexity, and composition
    feature extractor for the TextLens AI detection engine.
    """

    def __init__(self):
        self.feature_names = self._build_feature_names()

    @staticmethod
    def _build_feature_names() -> List[str]:
        """Returns the canonical ordered list of feature names."""
        return [
            # Layer 2 — Perplexity & Statistical Predictability (13 features)
            "l2_ngram_cross_entropy",
            "l2_ngram_log_perplexity",
            "l2_ngram_perplexity",
            "l2_sent_perplexity_mean",
            "l2_sent_perplexity_std",
            "l2_sent_perplexity_cv",
            "l2_sent_perplexity_min",
            "l2_sent_perplexity_max",
            "l2_predictability_high_prob_ratio",
            "l2_predictability_med_prob_ratio",
            "l2_predictability_low_prob_ratio",
            "l2_predictability_top10_ratio",
            "l2_predictability_top100_ratio",

            # Layer 3 — Burstiness & Sentence Variation (18 features)
            "l3_sentence_length_mean",
            "l3_sentence_length_var",
            "l3_sentence_length_std",
            "l3_sentence_length_cv",
            "l3_sentence_length_min",
            "l3_sentence_length_max",
            "l3_sentence_length_range",
            "l3_sentence_length_entropy",
            "l3_paragraph_length_mean",
            "l3_paragraph_length_var",
            "l3_paragraph_length_std",
            "l3_paragraph_length_cv",
            "l3_clause_indicators_density",
            "l3_comma_density",
            "l3_semicolon_density",
            "l3_colon_density",
            "l3_structural_regularity_score",
            "l3_sentence_length_autocorr",

            # Layer 4 — Stylometric Profiling (29 features)
            "l4_type_token_ratio",
            "l4_root_ttr",
            "l4_log_ttr",
            "l4_hapax_legomena_ratio",
            "l4_dis_legomena_ratio",
            "l4_stop_word_frequency",
            "l4_pronoun_frequency",
            "l4_first_person_pronoun_frequency",
            "l4_preposition_frequency",
            "l4_conjunction_frequency",
            "l4_determiner_frequency",
            "l4_auxiliary_frequency",
            "l4_comma_frequency",
            "l4_semicolon_frequency",
            "l4_em_dash_frequency",
            "l4_quotation_mark_frequency",
            "l4_exclamation_frequency",
            "l4_question_frequency",
            "l4_parentheses_frequency",
            "l4_lexical_entropy",
            "l4_standardized_entropy",
            "l4_simpson_diversity",
            "l4_yule_k_characteristic",
            "l4_avg_word_length",
            "l4_syllables_per_word_mean",
            "l4_polysyllable_ratio",
            "l4_academic_formulaic_density",
            "l4_technical_term_density",
            "l4_fairness_penalty_adjustment",

            # Layer 5 — Writing Structure & Composition Analysis (13 features)
            "l5_repeated_sentence_openings_ratio",
            "l5_max_consecutive_same_opening",
            "l5_lead_word_entropy",
            "l5_transition_word_density",
            "l5_transition_sentence_ratio",
            "l5_hallmark_phrase_density",
            "l5_opening_vs_body_length_ratio",
            "l5_paragraph_cohesion_score",
            "l5_structural_balance_index",
            "l5_paragraph_count",
            "l5_sentence_count",
            "l5_word_count",
            "l5_char_count",
        ]

    def get_feature_names(self) -> List[str]:
        """Returns the list of all feature names in fixed order."""
        return list(self.feature_names)

    # -----------------------------------------------------------------------
    # Evidence Sufficiency & Short Text Check
    # -----------------------------------------------------------------------
    def check_evidence_sufficiency(self, text: str) -> Dict[str, Any]:
        """
        Validates whether input text has sufficient evidence for reliable detection.
        If text has < 25 words (or < 150 characters), flags sufficient_evidence=False,
        provides a clear warning, and recommends UNCERTAIN handling.
        """
        if not text or not isinstance(text, str):
            return {
                "sufficient_evidence": False,
                "word_count": 0,
                "char_count": 0,
                "warning": "Text is empty or invalid. Sufficient evidence cannot be extracted.",
                "recommended_verdict": "UNCERTAIN",
                "min_words_required": 25,
                "min_chars_required": 150,
            }

        words = text.split()
        word_count = len(words)
        char_count = len(text.strip())

        is_sufficient = (word_count >= 25) and (char_count >= 150)
        warning = None
        recommended_verdict = None

        if not is_sufficient:
            recommended_verdict = "UNCERTAIN"
            if word_count == 0 or char_count == 0:
                warning = "Text is empty. Sufficient evidence cannot be extracted."
            elif word_count < 25 and char_count < 150:
                warning = (
                    f"Text is too short for reliable AI detection ({word_count} words, "
                    f"{char_count} characters; minimum required: 25 words and 150 characters). "
                    "Recommend UNCERTAIN."
                )
            elif word_count < 25:
                warning = (
                    f"Text contains only {word_count} words (minimum required: 25 words). "
                    "Recommend UNCERTAIN."
                )
            else:
                warning = (
                    f"Text contains only {char_count} characters (minimum required: 150 characters). "
                    "Recommend UNCERTAIN."
                )

        return {
            "sufficient_evidence": is_sufficient,
            "word_count": word_count,
            "char_count": char_count,
            "warning": warning,
            "recommended_verdict": recommended_verdict,
            "min_words_required": 25,
            "min_chars_required": 150,
        }

    # -----------------------------------------------------------------------
    # Tokenization & Segmentation
    # -----------------------------------------------------------------------
    @staticmethod
    def split_sentences(text: str) -> List[str]:
        """Splits text into sentences while protecting common abbreviations."""
        if not text or not text.strip():
            return []

        cleaned = text.strip()
        abbrevs = [
            'e.g.', 'i.e.', 'et al.', 'dr.', 'mr.', 'mrs.', 'ms.', 'prof.',
            'vs.', 'fig.', 'figs.', 'vol.', 'no.', 'approx.', 'est.'
        ]
        temp = cleaned
        for i, abb in enumerate(abbrevs):
            temp = re.sub(re.escape(abb), f"__ABB_{i}__", temp, flags=re.IGNORECASE)

        pattern = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9\"\'\(\[])|\n\s*\n+')
        parts = pattern.split(temp)
        sentences = []
        for p in parts:
            p = p.strip()
            if not p:
                continue
            for i, abb in enumerate(abbrevs):
                p = p.replace(f"__ABB_{i}__", abb)
            sentences.append(p)

        return sentences if sentences else [cleaned]

    @staticmethod
    def split_paragraphs(text: str) -> List[str]:
        """Splits text into paragraphs."""
        if not text or not text.strip():
            return []
        paras = [p.strip() for p in re.split(r'\n\s*\n+', text.strip()) if p.strip()]
        return paras if paras else [text.strip()]

    @staticmethod
    def tokenize_words(text: str) -> Tuple[List[str], List[str]]:
        """
        Tokenizes text into:
        1. raw_tokens: all whitespace-separated items.
        2. words: lowercased alphabetic tokens.
        """
        if not text:
            return [], []
        raw_tokens = text.split()
        words = []
        for t in raw_tokens:
            w = _clean_word(t)
            if w:
                words.append(w)
        return raw_tokens, words

    # -----------------------------------------------------------------------
    # Layer 2 — Perplexity & Statistical Predictability
    # -----------------------------------------------------------------------
    def _compute_word_conditional_logprob(self, w_prev: Optional[str], w_curr: str) -> float:
        """
        Evaluates log2 P(w_curr | w_prev) using calibrated unigram/bigram statistics
        and smoothed backoff.
        """
        # Bigram lookup
        if w_prev:
            bigram_key = (w_prev.lower(), w_curr.lower())
            if bigram_key in COMMON_BIGRAM_LOG_PROBS:
                return COMMON_BIGRAM_LOG_PROBS[bigram_key]

        # Unigram lookup
        w_lower = w_curr.lower()
        if w_lower in TOP_UNIGRAM_LOG_PROBS:
            unigram_logp = TOP_UNIGRAM_LOG_PROBS[w_lower]
        else:
            # Out-of-vocabulary penalty based on word length
            word_len = len(w_curr)
            unigram_logp = -13.5 - 0.25 * min(word_len, 12)

        # In bigram context, smooth with backoff weight
        if w_prev:
            return unigram_logp - 0.75
        return unigram_logp

    def _extract_layer2_perplexity(
        self,
        words: List[str],
        sentences: List[str]
    ) -> Dict[str, float]:
        """Calculates Layer 2 perplexity and predictability distribution features."""
        n_words = len(words)
        if n_words == 0:
            return {
                "l2_ngram_cross_entropy": 0.0,
                "l2_ngram_log_perplexity": 0.0,
                "l2_ngram_perplexity": 0.0,
                "l2_sent_perplexity_mean": 0.0,
                "l2_sent_perplexity_std": 0.0,
                "l2_sent_perplexity_cv": 0.0,
                "l2_sent_perplexity_min": 0.0,
                "l2_sent_perplexity_max": 0.0,
                "l2_predictability_high_prob_ratio": 0.0,
                "l2_predictability_med_prob_ratio": 0.0,
                "l2_predictability_low_prob_ratio": 0.0,
                "l2_predictability_top10_ratio": 0.0,
                "l2_predictability_top100_ratio": 0.0,
            }

        # Document-level token log probabilities
        token_logprobs = []
        high_prob_count = 0
        med_prob_count = 0
        low_prob_count = 0
        top10_count = 0
        top100_count = 0

        prev_w = None
        for w in words:
            logp = self._compute_word_conditional_logprob(prev_w, w)
            token_logprobs.append(logp)
            prob = 2.0 ** logp

            # Predictability distribution buckets
            if prob >= 0.04:
                high_prob_count += 1
            elif prob >= 0.005:
                med_prob_count += 1
            else:
                low_prob_count += 1

            if prob >= 0.06:
                top10_count += 1
            if prob >= 0.012:
                top100_count += 1

            prev_w = w

        # Document cross entropy & perplexity
        cross_entropy = -float(np.mean(token_logprobs)) if token_logprobs else 0.0
        doc_perplexity = float(2.0 ** min(cross_entropy, 30.0))

        # Sentence-level perplexity
        sent_perplexities = []
        for s in sentences:
            _, s_words = self.tokenize_words(s)
            if not s_words:
                continue
            s_logprobs = []
            s_prev = None
            for sw in s_words:
                s_logprobs.append(self._compute_word_conditional_logprob(s_prev, sw))
                s_prev = sw
            s_ce = -float(np.mean(s_logprobs)) if s_logprobs else 0.0
            s_ppl = float(2.0 ** min(s_ce, 30.0))
            sent_perplexities.append(s_ppl)

        if sent_perplexities:
            sent_ppl_mean = float(np.mean(sent_perplexities))
            sent_ppl_std = float(np.std(sent_perplexities)) if len(sent_perplexities) > 1 else 0.0
            sent_ppl_cv = _safe_div(sent_ppl_std, sent_ppl_mean)
            sent_ppl_min = float(np.min(sent_perplexities))
            sent_ppl_max = float(np.max(sent_perplexities))
        else:
            sent_ppl_mean = doc_perplexity
            sent_ppl_std = 0.0
            sent_ppl_cv = 0.0
            sent_ppl_min = doc_perplexity
            sent_ppl_max = doc_perplexity

        return {
            "l2_ngram_cross_entropy": _safe_float(cross_entropy),
            "l2_ngram_log_perplexity": _safe_float(cross_entropy),
            "l2_ngram_perplexity": _safe_float(doc_perplexity),
            "l2_sent_perplexity_mean": _safe_float(sent_ppl_mean),
            "l2_sent_perplexity_std": _safe_float(sent_ppl_std),
            "l2_sent_perplexity_cv": _safe_float(sent_ppl_cv),
            "l2_sent_perplexity_min": _safe_float(sent_ppl_min),
            "l2_sent_perplexity_max": _safe_float(sent_ppl_max),
            "l2_predictability_high_prob_ratio": _safe_div(high_prob_count, n_words),
            "l2_predictability_med_prob_ratio": _safe_div(med_prob_count, n_words),
            "l2_predictability_low_prob_ratio": _safe_div(low_prob_count, n_words),
            "l2_predictability_top10_ratio": _safe_div(top10_count, n_words),
            "l2_predictability_top100_ratio": _safe_div(top100_count, n_words),
        }

    # -----------------------------------------------------------------------
    # Layer 3 — Burstiness & Sentence Variation
    # -----------------------------------------------------------------------
    def _extract_layer3_burstiness(
        self,
        text: str,
        sentences: List[str],
        paragraphs: List[str],
        n_words: int
    ) -> Dict[str, float]:
        """Calculates Layer 3 burstiness and sentence variation features."""
        # Sentence word lengths
        sent_lengths = [len(s.split()) for s in sentences if s.strip()]
        n_sentences = len(sent_lengths)

        if n_sentences == 0:
            return {
                "l3_sentence_length_mean": 0.0,
                "l3_sentence_length_var": 0.0,
                "l3_sentence_length_std": 0.0,
                "l3_sentence_length_cv": 0.0,
                "l3_sentence_length_min": 0.0,
                "l3_sentence_length_max": 0.0,
                "l3_sentence_length_range": 0.0,
                "l3_sentence_length_entropy": 0.0,
                "l3_paragraph_length_mean": 0.0,
                "l3_paragraph_length_var": 0.0,
                "l3_paragraph_length_std": 0.0,
                "l3_paragraph_length_cv": 0.0,
                "l3_clause_indicators_density": 0.0,
                "l3_comma_density": 0.0,
                "l3_semicolon_density": 0.0,
                "l3_colon_density": 0.0,
                "l3_structural_regularity_score": 0.0,
                "l3_sentence_length_autocorr": 0.0,
            }

        sent_mean = float(np.mean(sent_lengths))
        sent_var = float(np.var(sent_lengths)) if n_sentences > 1 else 0.0
        sent_std = float(np.std(sent_lengths)) if n_sentences > 1 else 0.0
        sent_cv = _safe_div(sent_std, sent_mean)
        sent_min = float(np.min(sent_lengths))
        sent_max = float(np.max(sent_lengths))
        sent_range = float(sent_max - sent_min)

        # Sentence length binned entropy (<8, 8-15, 16-25, 26-38, >38)
        bins = [0, 0, 0, 0, 0]
        for l in sent_lengths:
            if l < 8:
                bins[0] += 1
            elif l <= 15:
                bins[1] += 1
            elif l <= 25:
                bins[2] += 1
            elif l <= 38:
                bins[3] += 1
            else:
                bins[4] += 1

        sent_entropy = 0.0
        for count in bins:
            if count > 0:
                p = count / n_sentences
                sent_entropy -= p * math.log2(p)

        # Paragraph length distributions
        para_lengths = [len(p.split()) for p in paragraphs if p.strip()]
        n_paras = len(para_lengths)
        if n_paras > 0:
            para_mean = float(np.mean(para_lengths))
            para_var = float(np.var(para_lengths)) if n_paras > 1 else 0.0
            para_std = float(np.std(para_lengths)) if n_paras > 1 else 0.0
            para_cv = _safe_div(para_std, para_mean)
        else:
            para_mean = float(n_words)
            para_var = 0.0
            para_std = 0.0
            para_cv = 0.0

        # Clause indicators & punctuation density per 100 words
        lower_text = text.lower()
        clause_count = sum(len(re.findall(r'\b' + re.escape(c) + r'\b', lower_text)) for c in CLAUSE_INDICATORS)
        comma_count = text.count(',')
        semicolon_count = text.count(';')
        colon_count = text.count(':')

        clause_density = _safe_div(clause_count * 100.0, n_words)
        comma_density = _safe_div(comma_count * 100.0, n_words)
        semicolon_density = _safe_div(semicolon_count * 100.0, n_words)
        colon_density = _safe_div(colon_count * 100.0, n_words)

        # Structural regularity score (uniform rhythm):
        # AI text has low sentence length variation and low delta difference between
        # consecutive sentences. High regularity score in [0, 1] indicates synthetic generation.
        if n_sentences > 1:
            consec_diffs = [abs(sent_lengths[i + 1] - sent_lengths[i]) for i in range(n_sentences - 1)]
            mean_consec_diff = float(np.mean(consec_diffs))
            norm_diff = _safe_div(mean_consec_diff, sent_mean + 1e-6)

            # Uniformity is high when CV is low (<0.35) and consecutive differences are small
            cv_uniformity = max(0.0, 1.0 - min(1.0, sent_cv / 0.70))
            diff_uniformity = max(0.0, 1.0 - min(1.0, norm_diff / 0.60))
            structural_regularity = 0.55 * cv_uniformity + 0.45 * diff_uniformity
        else:
            structural_regularity = 0.50

        # Sentence length autocorrelation (lag-1)
        if n_sentences > 2 and sent_std > 1e-6:
            centered = [l - sent_mean for l in sent_lengths]
            num = sum(centered[i] * centered[i + 1] for i in range(n_sentences - 1))
            den = sum(c * c for c in centered)
            autocorr = _safe_div(num, den)
        else:
            autocorr = 0.0

        return {
            "l3_sentence_length_mean": _safe_float(sent_mean),
            "l3_sentence_length_var": _safe_float(sent_var),
            "l3_sentence_length_std": _safe_float(sent_std),
            "l3_sentence_length_cv": _safe_float(sent_cv),
            "l3_sentence_length_min": _safe_float(sent_min),
            "l3_sentence_length_max": _safe_float(sent_max),
            "l3_sentence_length_range": _safe_float(sent_range),
            "l3_sentence_length_entropy": _safe_float(sent_entropy),
            "l3_paragraph_length_mean": _safe_float(para_mean),
            "l3_paragraph_length_var": _safe_float(para_var),
            "l3_paragraph_length_std": _safe_float(para_std),
            "l3_paragraph_length_cv": _safe_float(para_cv),
            "l3_clause_indicators_density": _safe_float(clause_density),
            "l3_comma_density": _safe_float(comma_density),
            "l3_semicolon_density": _safe_float(semicolon_density),
            "l3_colon_density": _safe_float(colon_density),
            "l3_structural_regularity_score": _safe_float(structural_regularity),
            "l3_sentence_length_autocorr": _safe_float(autocorr),
        }

    # -----------------------------------------------------------------------
    # Layer 4 — Stylometric Profiling & Fairness Safeguards
    # -----------------------------------------------------------------------
    def _extract_layer4_stylometrics(
        self,
        text: str,
        words: List[str],
        raw_tokens: List[str]
    ) -> Dict[str, float]:
        """Calculates Layer 4 stylometric profiling and fairness features."""
        n_words = len(words)
        if n_words == 0:
            return {
                "l4_type_token_ratio": 0.0,
                "l4_root_ttr": 0.0,
                "l4_log_ttr": 0.0,
                "l4_hapax_legomena_ratio": 0.0,
                "l4_dis_legomena_ratio": 0.0,
                "l4_stop_word_frequency": 0.0,
                "l4_pronoun_frequency": 0.0,
                "l4_first_person_pronoun_frequency": 0.0,
                "l4_preposition_frequency": 0.0,
                "l4_conjunction_frequency": 0.0,
                "l4_determiner_frequency": 0.0,
                "l4_auxiliary_frequency": 0.0,
                "l4_comma_frequency": 0.0,
                "l4_semicolon_frequency": 0.0,
                "l4_em_dash_frequency": 0.0,
                "l4_quotation_mark_frequency": 0.0,
                "l4_exclamation_frequency": 0.0,
                "l4_question_frequency": 0.0,
                "l4_parentheses_frequency": 0.0,
                "l4_lexical_entropy": 0.0,
                "l4_standardized_entropy": 0.0,
                "l4_simpson_diversity": 0.0,
                "l4_yule_k_characteristic": 0.0,
                "l4_avg_word_length": 0.0,
                "l4_syllables_per_word_mean": 0.0,
                "l4_polysyllable_ratio": 0.0,
                "l4_academic_formulaic_density": 0.0,
                "l4_technical_term_density": 0.0,
                "l4_fairness_penalty_adjustment": 0.0,
            }

        # Vocabulary counts
        word_counts = Counter(words)
        vocab_size = len(word_counts)

        # Vocabulary Diversity Metrics
        ttr = _safe_div(vocab_size, n_words)
        root_ttr = _safe_div(vocab_size, math.sqrt(n_words))
        log_ttr = _safe_div(math.log(max(vocab_size, 1)), math.log(max(n_words, 2)))

        hapax_count = sum(1 for c in word_counts.values() if c == 1)
        dis_count = sum(1 for c in word_counts.values() if c == 2)
        hapax_ratio = _safe_div(hapax_count, n_words)
        dis_ratio = _safe_div(dis_count, n_words)

        # Function Word Distribution
        stop_count = sum(1 for w in words if w in STOPWORDS)
        pronoun_count = sum(1 for w in words if w in PRONOUNS)
        first_person_count = sum(1 for w in words if w in FIRST_PERSON_PRONOUNS)
        prep_count = sum(1 for w in words if w in PREPOSITIONS)
        conj_count = sum(1 for w in words if w in CONJUNCTIONS)
        det_count = sum(1 for w in words if w in DETERMINERS)
        aux_count = sum(1 for w in words if w in AUXILIARY_VERBS)

        stop_freq = _safe_div(stop_count, n_words)
        pronoun_freq = _safe_div(pronoun_count, n_words)
        first_person_freq = _safe_div(first_person_count, n_words)
        prep_freq = _safe_div(prep_count, n_words)
        conj_freq = _safe_div(conj_count, n_words)
        det_freq = _safe_div(det_count, n_words)
        aux_freq = _safe_div(aux_count, n_words)

        # Punctuation Patterns (per 100 words)
        comma_count = text.count(',')
        semicolon_count = text.count(';')
        em_dash_count = text.count('—') + text.count('–') + text.count('--')
        quotation_count = text.count('"') + text.count("'") + text.count('“') + text.count('”') + text.count('‘') + text.count('’')
        exclamation_count = text.count('!')
        question_count = text.count('?')
        paren_count = text.count('(') + text.count(')') + text.count('[') + text.count(']')

        comma_freq = _safe_div(comma_count * 100.0, n_words)
        semicolon_freq = _safe_div(semicolon_count * 100.0, n_words)
        em_dash_freq = _safe_div(em_dash_count * 100.0, n_words)
        quotation_freq = _safe_div(quotation_count * 100.0, n_words)
        exclamation_freq = _safe_div(exclamation_count * 100.0, n_words)
        question_freq = _safe_div(question_count * 100.0, n_words)
        paren_freq = _safe_div(paren_count * 100.0, n_words)

        # Lexical Entropy & Simpson Diversity
        lexical_entropy = 0.0
        sum_p_sq = 0.0
        for count in word_counts.values():
            p = count / n_words
            lexical_entropy -= p * math.log2(p)
            sum_p_sq += p * p

        standardized_entropy = _safe_div(lexical_entropy, math.log2(max(vocab_size, 2)))
        simpson_diversity = 1.0 - sum_p_sq

        # Yule's K Characteristic: 10^4 * (sum(f_i * i^2) - N) / N^2
        freq_of_freqs = Counter(word_counts.values())
        sum_i2_fi = sum((i ** 2) * fi for i, fi in freq_of_freqs.items())
        yule_k = _safe_div(1e4 * (sum_i2_fi - n_words), n_words * n_words)

        # Word Length & Syllable Complexity
        word_lengths = [len(w) for w in words]
        avg_word_len = float(np.mean(word_lengths)) if word_lengths else 0.0

        syllables = [_count_syllables(w) for w in words]
        syllables_mean = float(np.mean(syllables)) if syllables else 1.0
        polysyllable_count = sum(1 for s in syllables if s >= 3)
        polysyllable_ratio = _safe_div(polysyllable_count, n_words)

        # Academic phraseology density
        lower_text = text.lower()
        academic_count = sum(
            len(re.findall(re.escape(phrase), lower_text))
            for phrase in ACADEMIC_PHRASES
        )
        academic_density = _safe_div(academic_count * 100.0, n_words)

        # Technical term density (acronyms, code identifiers, numbers with units)
        acronym_matches = len(re.findall(r'\b[A-Z]{2,6}\b', text))
        tech_symbols = len(re.findall(r'\b\d+(\.\d+)?(ms|hz|khz|mhz|ghz|kb|mb|gb|tb|cm|mm|nm|km|kg|mg|v|w|a|%)\b', lower_text))
        tech_identifiers = len(re.findall(r'\b[a-zA-Z]+_[a-zA-Z0-9]+\b', text))
        technical_density = _safe_div((acronym_matches + tech_symbols + tech_identifiers) * 100.0, n_words)

        # Fairness safeguard factor:
        # Non-native English (ESL) writers typically have simpler vocabulary (lower polysyllable ratio,
        # lower average word length, simpler syntax), while academic/technical writers have high
        # domain-term repetition and formulaic citation patterns.
        # This factor produces a calibrated fairness offset [0, 1] to prevent false AI penalties.
        esl_indicator = 0.0
        if syllables_mean < 1.35 and polysyllable_ratio < 0.10:
            esl_indicator += 0.40
        if avg_word_len < 4.4:
            esl_indicator += 0.30
        if first_person_freq > 0.035:
            esl_indicator += 0.30

        academic_indicator = min(1.0, (academic_density * 0.4) + (technical_density * 0.3))
        fairness_adjustment = min(1.0, max(esl_indicator, academic_indicator))

        return {
            "l4_type_token_ratio": _safe_float(ttr),
            "l4_root_ttr": _safe_float(root_ttr),
            "l4_log_ttr": _safe_float(log_ttr),
            "l4_hapax_legomena_ratio": _safe_float(hapax_ratio),
            "l4_dis_legomena_ratio": _safe_float(dis_ratio),
            "l4_stop_word_frequency": _safe_float(stop_freq),
            "l4_pronoun_frequency": _safe_float(pronoun_freq),
            "l4_first_person_pronoun_frequency": _safe_float(first_person_freq),
            "l4_preposition_frequency": _safe_float(prep_freq),
            "l4_conjunction_frequency": _safe_float(conj_freq),
            "l4_determiner_frequency": _safe_float(det_freq),
            "l4_auxiliary_frequency": _safe_float(aux_freq),
            "l4_comma_frequency": _safe_float(comma_freq),
            "l4_semicolon_frequency": _safe_float(semicolon_freq),
            "l4_em_dash_frequency": _safe_float(em_dash_freq),
            "l4_quotation_mark_frequency": _safe_float(quotation_freq),
            "l4_exclamation_frequency": _safe_float(exclamation_freq),
            "l4_question_frequency": _safe_float(question_freq),
            "l4_parentheses_frequency": _safe_float(paren_freq),
            "l4_lexical_entropy": _safe_float(lexical_entropy),
            "l4_standardized_entropy": _safe_float(standardized_entropy),
            "l4_simpson_diversity": _safe_float(simpson_diversity),
            "l4_yule_k_characteristic": _safe_float(yule_k),
            "l4_avg_word_length": _safe_float(avg_word_len),
            "l4_syllables_per_word_mean": _safe_float(syllables_mean),
            "l4_polysyllable_ratio": _safe_float(polysyllable_ratio),
            "l4_academic_formulaic_density": _safe_float(academic_density),
            "l4_technical_term_density": _safe_float(technical_density),
            "l4_fairness_penalty_adjustment": _safe_float(fairness_adjustment),
        }

    # -----------------------------------------------------------------------
    # Layer 5 — Writing Structure & Composition Analysis
    # -----------------------------------------------------------------------
    def _extract_layer5_composition(
        self,
        text: str,
        sentences: List[str],
        paragraphs: List[str],
        n_words: int
    ) -> Dict[str, float]:
        """Calculates Layer 5 writing structure, composition, and paragraph hierarchy features."""
        n_sentences = len(sentences)
        n_paras = len(paragraphs)
        char_count = len(text)

        if n_sentences == 0 or n_words == 0:
            return {
                "l5_repeated_sentence_openings_ratio": 0.0,
                "l5_max_consecutive_same_opening": 0.0,
                "l5_lead_word_entropy": 0.0,
                "l5_transition_word_density": 0.0,
                "l5_transition_sentence_ratio": 0.0,
                "l5_hallmark_phrase_density": 0.0,
                "l5_opening_vs_body_length_ratio": 0.0,
                "l5_paragraph_cohesion_score": 0.0,
                "l5_structural_balance_index": 0.0,
                "l5_paragraph_count": float(n_paras),
                "l5_sentence_count": 0.0,
                "l5_word_count": float(n_words),
                "l5_char_count": float(char_count),
            }

        # Sentence starters / openings
        lead_words = []
        for s in sentences:
            tokens = s.strip().split()
            if tokens:
                lead_w = _clean_word(tokens[0])
                if lead_w:
                    lead_words.append(lead_w)

        # Repeated sentence openings
        same_openings_count = 0
        max_consecutive_opening = 1 if lead_words else 0
        curr_streak = 1

        for i in range(len(lead_words) - 1):
            if lead_words[i] == lead_words[i + 1]:
                same_openings_count += 1
                curr_streak += 1
                if curr_streak > max_consecutive_opening:
                    max_consecutive_opening = curr_streak
            else:
                curr_streak = 1

        repeated_openings_ratio = _safe_div(same_openings_count, max(1, len(lead_words) - 1))

        # Entropy of sentence starters
        lead_counts = Counter(lead_words)
        lead_word_entropy = 0.0
        n_leads = len(lead_words)
        for count in lead_counts.values():
            p = count / n_leads
            lead_word_entropy -= p * math.log2(p)

        # Formulaic transition words & Hallmark AI phrases
        lower_text = text.lower()
        transition_occurrences = 0
        for marker in FORMULAIC_TRANSITIONS:
            # Match whole phrase or word
            pattern = r'\b' + re.escape(marker) + r'\b'
            transition_occurrences += len(re.findall(pattern, lower_text))

        transition_density = _safe_div(transition_occurrences * 100.0, n_words)

        # Ratio of sentences containing formulaic transitions
        trans_sentence_count = 0
        for s in sentences:
            s_lower = s.lower()
            if any(re.search(r'\b' + re.escape(m) + r'\b', s_lower) for m in FORMULAIC_TRANSITIONS):
                trans_sentence_count += 1
        trans_sentence_ratio = _safe_div(trans_sentence_count, n_sentences)

        # Hallmark LLM phrase density
        hallmark_count = 0
        for phrase in HALLMARK_PHRASES:
            pattern = r'\b' + re.escape(phrase) + r'\b'
            hallmark_count += len(re.findall(pattern, lower_text))
        hallmark_density = _safe_div(hallmark_count * 100.0, n_words)

        # Paragraph organization & hierarchy:
        # Opening sentence length vs body sentence length
        opening_lengths = []
        body_lengths = []
        for p in paragraphs:
            p_sents = self.split_sentences(p)
            if not p_sents:
                continue
            opening_lengths.append(len(p_sents[0].split()))
            for bs in p_sents[1:]:
                body_lengths.append(len(bs.split()))

        mean_opening = float(np.mean(opening_lengths)) if opening_lengths else 0.0
        mean_body = float(np.mean(body_lengths)) if body_lengths else mean_opening
        opening_vs_body_ratio = _safe_div(mean_opening, mean_body, default=1.0)

        # Paragraph cohesion score (Jaccard similarity between adjacent paragraphs)
        cohesion_scores = []
        for i in range(len(paragraphs) - 1):
            p1_words = {w for tok in paragraphs[i].split() for w in [_clean_word(tok)] if w and w not in STOPWORDS}
            p2_words = {w for tok in paragraphs[i + 1].split() for w in [_clean_word(tok)] if w and w not in STOPWORDS}
            if p1_words or p2_words:
                inter = len(p1_words.intersection(p2_words))
                union = len(p1_words.union(p2_words))
                cohesion_scores.append(_safe_div(inter, union))
        para_cohesion = float(np.mean(cohesion_scores)) if cohesion_scores else 0.50

        # Structural balance index: paragraph length uniformity
        para_lengths = [len(p.split()) for p in paragraphs if p.strip()]
        if len(para_lengths) > 1:
            p_mean = float(np.mean(para_lengths))
            p_std = float(np.std(para_lengths))
            p_cv = _safe_div(p_std, p_mean)
            structural_balance = max(0.0, 1.0 - min(1.0, p_cv))
        else:
            structural_balance = 1.0

        return {
            "l5_repeated_sentence_openings_ratio": _safe_float(repeated_openings_ratio),
            "l5_max_consecutive_same_opening": float(max_consecutive_opening),
            "l5_lead_word_entropy": _safe_float(lead_word_entropy),
            "l5_transition_word_density": _safe_float(transition_density),
            "l5_transition_sentence_ratio": _safe_float(trans_sentence_ratio),
            "l5_hallmark_phrase_density": _safe_float(hallmark_density),
            "l5_opening_vs_body_length_ratio": _safe_float(opening_vs_body_ratio),
            "l5_paragraph_cohesion_score": _safe_float(para_cohesion),
            "l5_structural_balance_index": _safe_float(structural_balance),
            "l5_paragraph_count": float(n_paras),
            "l5_sentence_count": float(n_sentences),
            "l5_word_count": float(n_words),
            "l5_char_count": float(char_count),
        }

    # -----------------------------------------------------------------------
    # Main Public Extraction API
    # -----------------------------------------------------------------------
    def extract_features(self, text: str) -> Dict[str, float]:
        """
        Extracts a flat dictionary of named numerical features covering:
        Layer 2 (Perplexity), Layer 3 (Burstiness), Layer 4 (Stylometry),
        and Layer 5 (Composition).

        All features are guaranteed to be finite floats without NaNs or Infs.
        """
        if not text or not isinstance(text, str) or not text.strip():
            # Return zeroed default feature vector for empty text
            return {name: 0.0 for name in self.feature_names}

        # Preprocessing
        sentences = self.split_sentences(text)
        paragraphs = self.split_paragraphs(text)
        raw_tokens, words = self.tokenize_words(text)
        n_words = len(words)

        # Multi-layer feature extraction
        l2_feats = self._extract_layer2_perplexity(words, sentences)
        l3_feats = self._extract_layer3_burstiness(text, sentences, paragraphs, n_words)
        l4_feats = self._extract_layer4_stylometrics(text, words, raw_tokens)
        l5_feats = self._extract_layer5_composition(text, sentences, paragraphs, n_words)

        # Merge flat features
        features: Dict[str, float] = {}
        features.update(l2_feats)
        features.update(l3_feats)
        features.update(l4_feats)
        features.update(l5_feats)

        # Final sanitization pass: guarantee finite floats for every feature
        for name in self.feature_names:
            if name not in features:
                features[name] = 0.0
            else:
                features[name] = _safe_float(features[name])

        return features

    def extract_feature_vector(
        self,
        text: str,
        feature_names: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Returns a 1D numeric numpy vector (dtype float64) suitable for ML models.
        If feature_names is provided, orders features by that list; otherwise uses
        the canonical list from get_feature_names().
        """
        feats = self.extract_features(text)
        names = feature_names if feature_names is not None else self.feature_names
        vec = [feats.get(name, 0.0) for name in names]
        return np.array(vec, dtype=np.float64)

    def extract_layered_features(self, text: str) -> Dict[str, Dict[str, float]]:
        """
        Returns features partitioned by layer for explainability and diagnostics:
        {
            "layer2_perplexity": {...},
            "layer3_burstiness": {...},
            "layer4_stylometry": {...},
            "layer5_composition": {...},
            "sufficiency": {...}
        }
        """
        sufficiency = self.check_evidence_sufficiency(text)
        flat_feats = self.extract_features(text)

        layer2 = {k: v for k, v in flat_feats.items() if k.startswith("l2_")}
        layer3 = {k: v for k, v in flat_feats.items() if k.startswith("l3_")}
        layer4 = {k: v for k, v in flat_feats.items() if k.startswith("l4_")}
        layer5 = {k: v for k, v in flat_feats.items() if k.startswith("l5_")}

        return {
            "layer2_perplexity": layer2,
            "layer3_burstiness": layer3,
            "layer4_stylometry": layer4,
            "layer5_composition": layer5,
            "sufficiency": sufficiency,
        }

    def get_feature_summary(self, text: str) -> Dict[str, Any]:
        """
        Returns a human-readable summary of key detection indicators.
        Useful for UI reports and diagnostic logging.
        """
        feats = self.extract_features(text)
        sufficiency = self.check_evidence_sufficiency(text)

        burstiness_verdict = (
            "High burstiness (Human-like)" if feats.get("l3_sentence_length_cv", 0.0) > 0.45
            else "Uniform rhythm (Synthetic-leaning)"
        )

        perplexity_stability = (
            "High perplexity variance" if feats.get("l2_sent_perplexity_cv", 0.0) > 0.35
            else "Uniform sentence perplexity (Synthetic-leaning)"
        )

        composition_verdict = (
            "Elevated formulaic transitions" if feats.get("l5_transition_word_density", 0.0) > 2.0
            else "Natural transitions"
        )

        return {
            "sufficiency": sufficiency,
            "key_metrics": {
                "sentence_length_mean": feats.get("l3_sentence_length_mean", 0.0),
                "sentence_length_cv": feats.get("l3_sentence_length_cv", 0.0),
                "type_token_ratio": feats.get("l4_type_token_ratio", 0.0),
                "ngram_perplexity": feats.get("l2_ngram_perplexity", 0.0),
                "transition_word_density": feats.get("l5_transition_word_density", 0.0),
                "structural_regularity": feats.get("l3_structural_regularity_score", 0.0),
                "fairness_adjustment": feats.get("l4_fairness_penalty_adjustment", 0.0),
            },
            "interpretations": {
                "burstiness": burstiness_verdict,
                "perplexity": perplexity_stability,
                "composition": composition_verdict,
            }
        }
