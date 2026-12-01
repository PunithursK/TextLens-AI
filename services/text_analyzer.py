"""
Text Analyzer for TextLens AI Text Detector.
Implements intelligent sentence-boundary chunking with controlled overlap,
evidence sufficiency verification, calibrated uncertainty thresholds (0.39 / 0.78),
passage-level classification, and word-weighted aggregation without double-counting.
"""

import re
from typing import List, Dict, Any, Optional, Tuple

from services.linguistic_features import LinguisticFeatureExtractor


class TextAnalyzer:
    def __init__(
        self,
        target_chunk_words: int = 120,
        min_chunk_words: int = 25,
        overlap_sentences: int = 1,
        uncertainty_lower: float = 0.39,
        uncertainty_upper: float = 0.78
    ):
        self.target_chunk_words = target_chunk_words
        self.min_chunk_words = min_chunk_words
        self.overlap_sentences = overlap_sentences
        self.uncertainty_lower = uncertainty_lower
        self.uncertainty_upper = uncertainty_upper
        self.linguistic_extractor = LinguisticFeatureExtractor()

    @staticmethod
    def split_into_sentences(text: str) -> List[str]:
        """Splits text into sentences preserving sentence boundary punctuation."""
        if not text:
            return []
        # Match sentences ending with ., !, ?, or newlines
        sentence_end = re.compile(r'(?<=[.!?])\s+(?=[A-Z0-9"\'])|\n\n+')
        raw_sentences = sentence_end.split(text.strip())
        sentences = [s.strip() for s in raw_sentences if s.strip()]
        return sentences if sentences else [text.strip()]

    def check_evidence_sufficiency(self, text: str) -> Dict[str, Any]:
        """
        Evaluates whether the input text contains sufficient linguistic evidence
        (minimum 25 words and 150 characters) for reliable AI detection.
        """
        return self.linguistic_extractor.check_evidence_sufficiency(text)

    def chunk_text(self, text: str, source_ref: str = "Section 1", page_num: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Chunks text into manageable passages respecting sentence boundaries
        with controlled overlap, tracking non-overlapping word counts to avoid double-counting.
        """
        sentences = self.split_into_sentences(text)
        if not sentences:
            return []

        chunks = []
        current_sentences = []
        current_word_count = 0
        chunk_idx = 1
        overlap_words_count = 0
        overlap_chars_count = 0

        for sent in sentences:
            words = sent.split()
            sent_word_count = len(words)

            if current_word_count + sent_word_count > self.target_chunk_words and current_sentences:
                # Emit current chunk
                chunk_text = " ".join(current_sentences)
                words_list = chunk_text.split()
                chunk_words = len(words_list)
                chunk_chars = len(chunk_text)

                unique_words = max(1, chunk_words - overlap_words_count)
                unique_chars = max(1, chunk_chars - overlap_chars_count)

                chunks.append({
                    "chunk_id": chunk_idx,
                    "text": chunk_text,
                    "word_count": chunk_words,
                    "unique_word_count": unique_words,
                    "char_count": chunk_chars,
                    "unique_char_count": unique_chars,
                    "source_ref": source_ref,
                    "page_num": page_num
                })
                chunk_idx += 1

                # Overlap: keep the last N sentence(s) for the next chunk
                if self.overlap_sentences > 0 and len(current_sentences) > self.overlap_sentences:
                    overlap_sents = current_sentences[-self.overlap_sentences:]
                    current_sentences = list(overlap_sents)
                    current_word_count = sum(len(s.split()) for s in current_sentences)
                    overlap_text = " ".join(overlap_sents)
                    overlap_words_count = len(overlap_text.split())
                    overlap_chars_count = len(overlap_text) + 1  # include whitespace separator
                else:
                    current_sentences = []
                    current_word_count = 0
                    overlap_words_count = 0
                    overlap_chars_count = 0

            current_sentences.append(sent)
            current_word_count += sent_word_count

        # Remaining sentences
        if current_sentences:
            chunk_text = " ".join(current_sentences)
            words_list = chunk_text.split()
            chunk_words = len(words_list)
            chunk_chars = len(chunk_text)

            # If last chunk is very small and we already have chunks, append to previous if possible
            if chunk_words < self.min_chunk_words and chunks:
                prev = chunks[-1]
                combined = prev["text"] + " " + chunk_text
                prev["text"] = combined
                prev["word_count"] = len(combined.split())
                prev["unique_word_count"] = prev.get("unique_word_count", prev["word_count"]) + chunk_words
                prev["char_count"] = len(combined)
                prev["unique_char_count"] = prev.get("unique_char_count", prev["char_count"]) + chunk_chars + 1
            else:
                unique_words = max(1, chunk_words - overlap_words_count)
                unique_chars = max(1, chunk_chars - overlap_chars_count)
                chunks.append({
                    "chunk_id": chunk_idx,
                    "text": chunk_text,
                    "word_count": chunk_words,
                    "unique_word_count": unique_words,
                    "char_count": chunk_chars,
                    "unique_char_count": unique_chars,
                    "source_ref": source_ref,
                    "page_num": page_num
                })

        return chunks

    def chunk_extracted_document(self, doc_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Chunks extracted document (PDF or DOCX) while retaining exact
        page numbers and paragraph references.
        """
        file_type = doc_data.get("file_type", "")
        all_chunks = []
        global_chunk_idx = 1

        if file_type == "pdf":
            pages = doc_data.get("pages", [])
            for page in pages:
                p_num = page.get("page_num", 1)
                p_text = page.get("text", "").strip()
                if not p_text:
                    continue
                p_chunks = self.chunk_text(p_text, source_ref=f"Page {p_num}", page_num=p_num)
                for c in p_chunks:
                    c["chunk_id"] = global_chunk_idx
                    global_chunk_idx += 1
                    all_chunks.append(c)

        elif file_type == "docx":
            paragraphs = doc_data.get("paragraphs", [])
            for p in paragraphs:
                p_text = p.get("text", "").strip()
                sec_ref = p.get("section_ref", f"Paragraph {p.get('index', 1)}")
                if not p_text:
                    continue
                p_chunks = self.chunk_text(p_text, source_ref=sec_ref, page_num=None)
                for c in p_chunks:
                    c["chunk_id"] = global_chunk_idx
                    global_chunk_idx += 1
                    all_chunks.append(c)

        else:
            # Raw text
            text = doc_data.get("text", "")
            all_chunks = self.chunk_text(text, source_ref="Full Text", page_num=None)

        return all_chunks

    def classify_probability(self, ai_prob: float, text: Optional[str] = None) -> Tuple[str, bool]:
        """
        Calibrated 3-way classification:
        - AI-WRITTEN (ai_prob >= uncertainty_upper, default 0.78)
        - HUMAN-WRITTEN (ai_prob <= uncertainty_lower, default 0.39)
        - UNCERTAIN (between lower and upper, 0.39 < ai_prob < 0.78, or insufficient evidence)
        """
        if text:
            suff = self.check_evidence_sufficiency(text)
            if not suff.get("sufficient_evidence", True):
                return "UNCERTAIN", True

        if ai_prob >= self.uncertainty_upper:
            return "AI-WRITTEN", False
        elif ai_prob <= self.uncertainty_lower:
            return "HUMAN-WRITTEN", False
        else:
            return "UNCERTAIN", True

    def aggregate_analysis(self, analyzed_passages: List[Dict[str, Any]], doc_metadata: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        Computes document-level statistics using word-weighted aggregation.
        Avoids double-counting overlapping sentences by utilizing non-overlapping word counts.
        Enforces evidence sufficiency constraints (< 25 words or < 150 chars -> UNCERTAIN).
        """
        has_unique_counts = any("unique_word_count" in p for p in analyzed_passages)
        if has_unique_counts:
            total_words = sum(p.get("unique_word_count", p.get("word_count", 0)) for p in analyzed_passages)
            total_chars = sum(p.get("unique_char_count", p.get("char_count", 0)) for p in analyzed_passages)
        else:
            total_words = sum(p.get("word_count", 0) for p in analyzed_passages)
            total_chars = sum(p.get("char_count", 0) for p in analyzed_passages)

        total_passages = len(analyzed_passages)

        # Full concatenated text for evidence sufficiency verification
        full_text = " ".join(p.get("text", "") for p in analyzed_passages)
        evidence_check = self.check_evidence_sufficiency(full_text)
        is_insufficient = (not evidence_check.get("sufficient_evidence", True)) or (total_words < 25) or (total_chars < 150)

        if total_words == 0 or total_passages == 0:
            return {
                "overall_prediction": "UNCERTAIN",
                "ai_percentage": 0.0,
                "human_percentage": 0.0,
                "uncertain_percentage": 100.0,
                "confidence": 50.0,
                "total_words": 0,
                "total_chars": 0,
                "total_passages": 0,
                "ai_passages_count": 0,
                "human_passages_count": 0,
                "uncertain_passages_count": 0,
                "ai_passages": [],
                "human_passages": [],
                "uncertain_passages": [],
                "all_passages": [],
                "chunks": [],
                "insufficient_evidence": True,
                "insufficient_evidence_warning": "No text content detected for analysis.",
                "warning": "No text content detected for analysis.",
                "methodology": "Word-weighted aggregation",
                "disclaimer": "AI-text detection is inherently probabilistic."
            }

        ai_words = 0
        human_words = 0
        uncertain_words = 0

        ai_passages = []
        human_passages = []
        uncertain_passages = []

        # Weighted sum of probabilities using non-overlapping word weights
        weighted_ai_prob_sum = 0.0

        for p in analyzed_passages:
            w = p.get("unique_word_count", p.get("word_count", 0)) if has_unique_counts else p.get("word_count", 0)
            ai_p = p.get("ai_probability", 0.5)
            weighted_ai_prob_sum += (ai_p * w)

            cat = p.get("classification", "UNCERTAIN")
            if cat == "AI-WRITTEN":
                ai_words += w
                ai_passages.append(p)
            elif cat == "HUMAN-WRITTEN":
                human_words += w
                human_passages.append(p)
            else:
                uncertain_words += w
                uncertain_passages.append(p)

        ai_percentage = round((ai_words / total_words) * 100.0, 2)
        human_percentage = round((human_words / total_words) * 100.0, 2)
        uncertain_percentage = round((uncertain_words / total_words) * 100.0, 2)

        # Average word-weighted AI probability
        mean_weighted_ai_prob = weighted_ai_prob_sum / total_words

        if is_insufficient:
            overall_pred = "UNCERTAIN"
            confidence = 50.0
            warning_msg = evidence_check.get(
                "warning",
                f"Text contains insufficient evidence for reliable AI detection ({total_words} words, {total_chars} characters; minimum required: 25 words and 150 characters). Recommend UNCERTAIN."
            )
        else:
            warning_msg = None
            # Prediction based on highest word contribution or threshold
            if ai_percentage > human_percentage and ai_percentage > uncertain_percentage and ai_percentage >= 45.0:
                overall_pred = "AI-WRITTEN"
                confidence = round(max(ai_percentage, mean_weighted_ai_prob * 100), 1)
            elif human_percentage > ai_percentage and human_percentage > uncertain_percentage and human_percentage >= 45.0:
                overall_pred = "HUMAN-WRITTEN"
                confidence = round(max(human_percentage, (1.0 - mean_weighted_ai_prob) * 100), 1)
            else:
                overall_pred = "UNCERTAIN"
                confidence = round(max(uncertain_percentage, 50.0), 1)

        result = {
            "overall_prediction": overall_pred,
            "ai_percentage": ai_percentage,
            "human_percentage": human_percentage,
            "uncertain_percentage": uncertain_percentage,
            "confidence": confidence,
            "total_words": total_words,
            "total_chars": total_chars,
            "total_passages": total_passages,
            "ai_passages_count": len(ai_passages),
            "human_passages_count": len(human_passages),
            "uncertain_passages_count": len(uncertain_passages),
            "ai_passages": ai_passages,
            "human_passages": human_passages,
            "uncertain_passages": uncertain_passages,
            "all_passages": analyzed_passages,
            "chunks": analyzed_passages,
            "insufficient_evidence": is_insufficient,
            "insufficient_evidence_warning": warning_msg,
            "warning": warning_msg,
            "evidence_details": {
                "sufficient": not is_insufficient,
                "word_count": total_words,
                "char_count": total_chars,
                "min_words": 25,
                "min_chars": 150
            },
            "methodology": (
                "Word-weighted aggregation: Each passage probability is weighted by its exact non-overlapping word count "
                f"across sentence boundaries. Passages with AI probability >= {self.uncertainty_upper*100:.0f}% "
                f"are classified as AI-Written; <= {self.uncertainty_lower*100:.0f}% as Human-Written; and "
                f"between {self.uncertainty_lower*100:.0f}%-{self.uncertainty_upper*100:.0f}% as Uncertain. "
                "The document totals reflect the percentage of total words in each respective category."
            ),
            "disclaimer": (
                "AI-text detection is inherently probabilistic based on multi-layer linguistic analysis, "
                "statistical perplexity, burstiness variation, and stylometric distributions. "
                "It cannot definitively establish authorship with 100% certainty."
            )
        }

        if doc_metadata:
            result["metadata"] = doc_metadata

        return result

    def analyze_document_blocks_and_sentences(
        self,
        extracted_doc: Dict[str, Any],
        model_service: Any,
        ai_sentence_threshold: float = 0.55
    ) -> Dict[str, Any]:
        """
        Deep sentence-level and logical block-level analysis for the AI Content Detection report.
        Identifies exact sentences with AI-generated patterns, groups them into logical blocks,
        and computes word-weighted contributions ensuring mathematical consistency with total AI score.
        """
        file_type = extracted_doc.get("file_type", "")
        raw_blocks: List[Dict[str, Any]] = []

        if file_type == "pdf":
            pages = extracted_doc.get("pages", [])
            for page in pages:
                p_num = page.get("page_num", 1)
                p_text = page.get("text", "").strip()
                if not p_text:
                    continue
                # Split page into logical paragraphs
                paras = [p.strip() for p in re.split(r'\n\s*\n', p_text) if p.strip()]
                for para_idx, para in enumerate(paras):
                    raw_blocks.append({
                        "page_num": p_num,
                        "paragraph_idx": para_idx + 1,
                        "source_ref": f"Page {p_num}, Para {para_idx + 1}",
                        "text": para
                    })
        elif file_type == "docx":
            paragraphs = extracted_doc.get("paragraphs", [])
            for p in paragraphs:
                txt = p.get("text", "").strip()
                if not txt:
                    continue
                raw_blocks.append({
                    "page_num": None,
                    "paragraph_idx": p.get("index", 1),
                    "source_ref": p.get("section_ref", f"Paragraph {p.get('index', 1)}"),
                    "text": txt
                })
        else:
            txt = extracted_doc.get("text", "").strip()
            paras = [p.strip() for p in re.split(r'\n\s*\n', txt) if p.strip()]
            if not paras and txt:
                paras = [txt]
            for para_idx, para in enumerate(paras):
                raw_blocks.append({
                    "page_num": None,
                    "paragraph_idx": para_idx + 1,
                    "source_ref": f"Paragraph {para_idx + 1}",
                    "text": para
                })

        if not raw_blocks:
            return {
                "ai_percentage": 0.0,
                "human_percentage": 100.0,
                "excluded_percentage": 0.0,
                "total_words": 0,
                "total_sentences": 0,
                "total_blocks": 0,
                "included_blocks": 0,
                "excluded_blocks": 0,
                "ai_matched_words": 0,
                "blocks": [],
                "sentences": [],
                "flagged_blocks": []
            }

        # Step 1: Sentence segmentation per block
        all_sentences: List[Dict[str, Any]] = []
        global_sent_id = 1
        total_document_words = 0

        for b in raw_blocks:
            b_text = b["text"]
            b_sents = self.split_into_sentences(b_text)
            b["sentences"] = []
            b_word_count = 0

            for s_idx, sent in enumerate(b_sents):
                sent_words = sent.split()
                w_count = len(sent_words)
                b_word_count += w_count
                total_document_words += w_count

                # Create sentence entry
                sent_obj = {
                    "sentence_id": global_sent_id,
                    "block_index": len(all_sentences),
                    "page_num": b["page_num"],
                    "paragraph_idx": b["paragraph_idx"],
                    "source_ref": b["source_ref"],
                    "sentence_idx_in_block": s_idx + 1,
                    "text": sent,
                    "word_count": w_count,
                    "char_count": len(sent),
                    # Probe context: if sentence is short (< 20 words), include paragraph context for feature extraction
                    "probe_text": b_text if w_count < 20 else sent
                }
                global_sent_id += 1
                all_sentences.append(sent_obj)
                b["sentences"].append(sent_obj)

            b["word_count"] = b_word_count
            b["sentences_count"] = len(b_sents)

        # Step 2: Batch inference for all sentences
        probe_texts = [s["probe_text"] for s in all_sentences]
        probs = model_service.predict_batch_proba(probe_texts)

        total_ai_words = 0
        for sent_obj, prob in zip(all_sentences, probs):
            ai_p = prob["ai_probability"]
            human_p = prob["human_probability"]
            sent_obj["ai_probability"] = ai_p
            sent_obj["human_probability"] = human_p

            if ai_p >= ai_sentence_threshold:
                sent_obj["is_flagged"] = True
                sent_obj["classification"] = "AI-PATTERN"
                total_ai_words += sent_obj["word_count"]
            else:
                sent_obj["is_flagged"] = False
                sent_obj["classification"] = "HUMAN-WRITTEN"

        # Step 3: Identify blocks with AI-pattern signal
        flagged_blocks: List[Dict[str, Any]] = []
        block_counter = 1

        for b in raw_blocks:
            flagged_sents = [s for s in b["sentences"] if s.get("is_flagged")]
            if flagged_sents:
                block_ai_words = sum(s["word_count"] for s in flagged_sents)
                ai_pct_contribution = round((block_ai_words / max(1, total_document_words)) * 100.0, 2)
                
                block_entry = {
                    "block_id": block_counter,
                    "page_num": b["page_num"],
                    "paragraph_idx": b["paragraph_idx"],
                    "source_ref": b["source_ref"],
                    "sentences_count": b["sentences_count"],
                    "words_count": b["word_count"],
                    "ai_matched_words": block_ai_words,
                    "ai_matched_percentage": ai_pct_contribution,
                    "status": "INCLUDED",
                    "text": b["text"],
                    "sentences": b["sentences"]
                }
                # Tag sentences in this block with the block_id marker
                for s in b["sentences"]:
                    s["block_id"] = block_counter

                flagged_blocks.append(block_entry)
                block_counter += 1
            else:
                for s in b["sentences"]:
                    s["block_id"] = None

        # Overall AI percentage
        overall_ai_pct = round((total_ai_words / max(1, total_document_words)) * 100.0, 2)
        overall_human_pct = round(100.0 - overall_ai_pct, 2)
        excluded_pct = 0.0

        return {
            "ai_percentage": overall_ai_pct,
            "human_percentage": overall_human_pct,
            "excluded_percentage": excluded_pct,
            "total_words": total_document_words,
            "total_sentences": len(all_sentences),
            "total_blocks": len(flagged_blocks),
            "included_blocks": len(flagged_blocks),
            "excluded_blocks": 0,
            "ai_matched_words": total_ai_words,
            "raw_blocks": raw_blocks,
            "blocks": flagged_blocks,
            "flagged_blocks": flagged_blocks,
            "sentences": all_sentences,
            "methodology": {
                "title": "How Detection Works",
                "content": (
                    "TextLens evaluates text across multiple complementary analytical layers including statistical "
                    "perplexity, burstiness distribution, stylometric profiling, and calibrated feature ensembles. "
                    "Sentences exhibiting elevated AI-generated statistical signals are flagged and grouped into logical blocks. "
                    "Block scores reflect word-weighted contributions to the overall document score."
                ),
                "why_scores_vary": (
                    "Detection systems utilize distinct training corpora, feature formulations, and decision thresholds. "
                    "Formal, technical, or template-driven human text may present elevated statistical regularity, "
                    "which our calibrated model accounts for through multi-layer verification."
                ),
                "how_to_use": (
                    "This report provides an evidentiary foundation for authorship evaluation. "
                    "AI detection results are probabilistic indicators and should be evaluated alongside drafts, "
                    "version history, and academic context rather than treated as definitive proof of authorship."
                )
            }
        }

