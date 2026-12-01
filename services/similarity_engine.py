"""
TextLens Similarity Detection Engine.
Implements local comparison corpus search, normalized n-gram shingling,
near-duplicate passage matching, quotation & bibliography exclusion,
source aggregation, deduplication, and inline document span annotation.
"""

import os
import re
import json
import string
import unicodedata
from typing import List, Dict, Any, Optional, Tuple, Set


# Distinct high-contrast color palette for similarity source highlighting
SOURCE_PALETTE = [
    {
        "badge_bg": "#EC4899", "highlight_bg": "#FCE7F3", "border": "#DB2777", "text": "#831843",
        "dark_bg": "rgba(219, 39, 119, 0.22)", "dark_bg_hover": "rgba(219, 39, 119, 0.34)", "dark_text": "#F8FAFC"
    },  # 1: Pink / Magenta
    {
        "badge_bg": "#EF4444", "highlight_bg": "#FEE2E2", "border": "#DC2626", "text": "#7F1D1D",
        "dark_bg": "rgba(220, 38, 38, 0.22)", "dark_bg_hover": "rgba(220, 38, 38, 0.34)", "dark_text": "#F8FAFC"
    },  # 2: Red
    {
        "badge_bg": "#F97316", "highlight_bg": "#FFEDD5", "border": "#EA580C", "text": "#7C2D12",
        "dark_bg": "rgba(234, 88, 12, 0.22)", "dark_bg_hover": "rgba(234, 88, 12, 0.34)", "dark_text": "#F8FAFC"
    },  # 3: Coral / Orange
    {
        "badge_bg": "#06B6D4", "highlight_bg": "#CFFAFE", "border": "#0891B2", "text": "#164E63",
        "dark_bg": "rgba(8, 145, 178, 0.24)", "dark_bg_hover": "rgba(8, 145, 178, 0.36)", "dark_text": "#F8FAFC"
    },  # 4: Cyan / Teal
    {
        "badge_bg": "#8B5CF6", "highlight_bg": "#EDE9FE", "border": "#7C3AED", "text": "#4C1D95",
        "dark_bg": "rgba(124, 58, 237, 0.24)", "dark_bg_hover": "rgba(124, 58, 237, 0.36)", "dark_text": "#F8FAFC"
    },  # 5: Purple / Violet
    {
        "badge_bg": "#10B981", "highlight_bg": "#D1FAE5", "border": "#059669", "text": "#064E3B",
        "dark_bg": "rgba(5, 150, 105, 0.22)", "dark_bg_hover": "rgba(5, 150, 105, 0.34)", "dark_text": "#F8FAFC"
    },  # 6: Emerald
    {
        "badge_bg": "#3B82F6", "highlight_bg": "#DBEAFE", "border": "#2563EB", "text": "#1E3A8A",
        "dark_bg": "rgba(37, 99, 235, 0.24)", "dark_bg_hover": "rgba(37, 99, 235, 0.36)", "dark_text": "#F8FAFC"
    },  # 7: Royal Blue
    {
        "badge_bg": "#EAB308", "highlight_bg": "#FEF9C3", "border": "#CA8A04", "text": "#713F12",
        "dark_bg": "rgba(202, 138, 4, 0.22)", "dark_bg_hover": "rgba(202, 138, 4, 0.34)", "dark_text": "#F8FAFC"
    },  # 8: Amber
]


class SimilarityEngine:
    def __init__(
        self,
        corpus_dir: Optional[str] = None,
        min_match_words: int = 14,
        ngram_size: int = 8
    ):
        base_dir = os.path.dirname(os.path.dirname(__file__))
        self.corpus_dir = corpus_dir or os.path.join(base_dir, "corpus")
        os.makedirs(self.corpus_dir, exist_ok=True)
        self.min_match_words = min_match_words
        self.ngram_size = ngram_size
        self.corpus: List[Dict[str, Any]] = []
        self._load_corpus()

    def _load_corpus(self):
        """Loads and pre-indexes text documents in the local comparison corpus."""
        self.corpus = []
        if not os.path.exists(self.corpus_dir):
            return

        for fname in os.listdir(self.corpus_dir):
            if fname.endswith(".json"):
                fpath = os.path.join(self.corpus_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        if isinstance(data, list):
                            self.corpus.extend(data)
                        elif isinstance(data, dict):
                            self.corpus.append(data)
                except Exception:
                    continue
            elif fname.endswith(".txt"):
                fpath = os.path.join(self.corpus_dir, fname)
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        text = f.read()
                        doc_id = os.path.splitext(fname)[0]
                        self.corpus.append({
                            "source_id": doc_id,
                            "title": doc_id.replace("_", " ").title(),
                            "domain": "local_corpus.org",
                            "source_type": "Local Corpus",
                            "text": text
                        })
                except Exception:
                    continue

        # Prepare tokens and ngrams for indexed items
        for item in self.corpus:
            if "words" not in item:
                words, spans = self.tokenize_with_spans(item.get("text", ""))
                item["words"] = words
                item["spans"] = spans
                item["norm_words"] = [self.normalize_token(w) for w in words]

    def add_document_to_corpus(
        self,
        source_id: str,
        title: str,
        domain: str,
        source_type: str,
        text: str
    ):
        """Adds a document to the local corpus and persists it."""
        doc = {
            "source_id": source_id,
            "title": title,
            "domain": domain,
            "source_type": source_type,
            "text": text
        }
        words, spans = self.tokenize_with_spans(text)
        doc["words"] = words
        doc["spans"] = spans
        doc["norm_words"] = [self.normalize_token(w) for w in words]
        self.corpus.append(doc)

        # Persist to json
        out_path = os.path.join(self.corpus_dir, f"{source_id}.json")
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({
                    "source_id": source_id,
                    "title": title,
                    "domain": domain,
                    "source_type": source_type,
                    "text": text
                }, f, indent=2)
        except Exception:
            pass

    @staticmethod
    def normalize_token(token: str) -> str:
        """Strips punctuation, accents, and folds case."""
        t = unicodedata.normalize('NFKD', token).lower()
        t = "".join(c for c in t if c.isalnum())
        return t

    @staticmethod
    def tokenize_with_spans(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
        """Tokenizes text into words while keeping exact character start and end spans."""
        words = []
        spans = []
        for m in re.finditer(r'\S+', text):
            words.append(m.group(0))
            spans.append((m.start(), m.end()))
        return words, spans

    @staticmethod
    def find_quotations(text: str) -> List[Tuple[int, int]]:
        """Finds character spans of quotations in text."""
        quote_spans = []
        # Double quotes, smart quotes, single quotes
        patterns = [
            r'\"[^\"]{10,}\"',
            r'“[^”]{10,}”',
            r'‘[^’]{10,}’',
            r'\'[^\'\n]{15,}\''
        ]
        for pat in patterns:
            for m in re.finditer(pat, text):
                quote_spans.append((m.start(), m.end()))
        return quote_spans

    @staticmethod
    def find_bibliography_span(text: str) -> Optional[Tuple[int, int]]:
        """Detects the References / Bibliography section and returns its span to end of doc."""
        # Look for section header on its own line
        pat = r'(?im)^(?:(?:\d+\.?\s*)?(?:references|bibliography|works\s+cited|literature\s+cited))\s*$'
        matches = list(re.finditer(pat, text))
        if matches:
            # Take the match that occurs in the latter half of the document if possible
            chosen = matches[-1]
            return (chosen.start(), len(text))
        return None

    def calculate_similarity(
        self,
        document_text: str,
        options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """
        Calculates similarity against the indexed local corpus with configurable exclusions.
        Returns matched sources, exact character-level passage spans, and similarity bands.
        """
        opts = options or {}
        exclude_quotes = opts.get("exclude_quotes", True)
        exclude_references = opts.get("exclude_references", True)
        min_words = opts.get("min_words", self.min_match_words)

        words, spans = self.tokenize_with_spans(document_text)
        total_doc_words = len(words)
        total_doc_chars = len(document_text)

        if total_doc_words == 0:
            return self._empty_result(total_doc_words, total_doc_chars, opts)

        # 1. Identify excluded character spans
        excluded_char_spans: List[Tuple[int, int, str]] = []
        if exclude_quotes:
            for q_start, q_end in self.find_quotations(document_text):
                excluded_char_spans.append((q_start, q_end, "quotation"))

        if exclude_references:
            bib_span = self.find_bibliography_span(document_text)
            if bib_span:
                excluded_char_spans.append((bib_span[0], bib_span[1], "bibliography"))

        # Map excluded character spans to word indices
        excluded_word_indices: Set[int] = set()
        quotes_word_count = 0
        references_word_count = 0

        for w_idx, (w_start, w_end) in enumerate(spans):
            for e_start, e_end, e_type in excluded_char_spans:
                if not (w_end <= e_start or w_start >= e_end):
                    excluded_word_indices.add(w_idx)
                    if e_type == "quotation":
                        quotes_word_count += 1
                    elif e_type == "bibliography":
                        references_word_count += 1
                    break

        norm_words = [self.normalize_token(w) for w in words]

        # 2. Build N-gram index of the document for words not excluded
        doc_shingles: Dict[Tuple[str, ...], List[int]] = {}
        shingle_len = min(self.ngram_size, max(3, min_words // 2))

        for i in range(len(norm_words) - shingle_len + 1):
            if any((i + k) in excluded_word_indices for k in range(shingle_len)):
                continue
            shingle = tuple(norm_words[i:i + shingle_len])
            if any(len(t) > 2 for t in shingle):  # filter pure stopwords
                doc_shingles.setdefault(shingle, []).append(i)

        # 3. Match against corpus documents
        raw_matches: List[Dict[str, Any]] = []

        for c_idx, corpus_doc in enumerate(self.corpus):
            c_norm = corpus_doc["norm_words"]
            c_len = len(c_norm)
            if c_len < shingle_len:
                continue

            # Slide over corpus
            c_matches_ranges: List[Tuple[int, int, int, int]] = []  # (doc_start, doc_end, c_start, c_end)

            c_i = 0
            while c_i <= c_len - shingle_len:
                c_shingle = tuple(c_norm[c_i:c_i + shingle_len])
                if c_shingle in doc_shingles:
                    # Match found! Extend as far as possible
                    best_doc_start = None
                    best_match_len = 0
                    for d_i in doc_shingles[c_shingle]:
                        # Extend forward
                        ext = 0
                        while (c_i + ext < c_len and 
                               d_i + ext < len(norm_words) and 
                               c_norm[c_i + ext] == norm_words[d_i + ext] and
                               (d_i + ext) not in excluded_word_indices):
                            ext += 1
                        if ext > best_match_len:
                            best_match_len = ext
                            best_doc_start = d_i

                    if best_match_len >= shingle_len:
                        c_matches_ranges.append((
                            best_doc_start,
                            best_doc_start + best_match_len,
                            c_i,
                            c_i + best_match_len
                        ))
                        c_i += best_match_len
                        continue
                c_i += 1

            # Merge contiguous or overlapping matches within this source
            merged_ranges = self._merge_word_ranges(c_matches_ranges)

            for d_start, d_end, cs_start, cs_end in merged_ranges:
                w_count = d_end - d_start
                # Reconstruct text snippet & count verbatim vs near words genuinely
                doc_words_slice = words[d_start:d_end]
                corpus_words_slice = corpus_doc.get("words", [])[cs_start:cs_end]
                doc_snippet = " ".join(doc_words_slice)
                corpus_snippet = " ".join(corpus_words_slice) if corpus_words_slice else doc_snippet
                if len(corpus_words_slice) == w_count:
                    exact_w_cnt = sum(
                        1 for dw, cw in zip(doc_words_slice, corpus_words_slice)
                        if dw.lower() == cw.lower()
                    )
                else:
                    # Shingled sub-matches where gap <= 3 may differ in token count slightly
                    c_set = {cw.lower() for cw in corpus_words_slice}
                    exact_w_cnt = sum(1 for dw in doc_words_slice if dw.lower() in c_set)
                near_w_cnt = max(0, w_count - exact_w_cnt)
                char_start = spans[d_start][0]
                char_end = spans[d_end - 1][1]

                raw_matches.append({
                    "source_id": corpus_doc["source_id"],
                    "source_title": corpus_doc["title"],
                    "source_domain": corpus_doc.get("domain", "local-corpus"),
                    "source_type": corpus_doc.get("source_type", "Publication"),
                    "doc_word_start": d_start,
                    "doc_word_end": d_end,
                    "char_start": char_start,
                    "char_end": char_end,
                    "word_count": w_count,
                    "exact_word_count": exact_w_cnt,
                    "near_word_count": near_w_cnt,
                    "matched_text": doc_snippet,
                    "source_matched_text": corpus_snippet,
                    "is_short_match": w_count < min_words
                })

        # 4. Filter short matches (< min_words) and track them
        valid_matches = []
        short_matches = []
        short_match_words = 0

        for m in raw_matches:
            if m["word_count"] < min_words:
                short_matches.append(m)
                short_match_words += m["word_count"]
            else:
                valid_matches.append(m)

        # 5. Deduplicate overlapping matches across sources
        # Sort by word_count descending so longer matches win
        valid_matches.sort(key=lambda x: x["word_count"], reverse=True)
        covered_words: Set[int] = set()
        deduped_matches: List[Dict[str, Any]] = []

        for m in valid_matches:
            match_word_set = set(range(m["doc_word_start"], m["doc_word_end"]))
            # If at least 50% of the match is new words not covered yet
            uncovered = match_word_set - covered_words
            if len(uncovered) >= min(8, min_words // 2):
                covered_words.update(match_word_set)
                deduped_matches.append(m)

        # 6. Group and aggregate by source
        sources_map: Dict[str, Dict[str, Any]] = {}
        for m in deduped_matches:
            s_id = m["source_id"]
            if s_id not in sources_map:
                sources_map[s_id] = {
                    "source_id": s_id,
                    "source_title": m["source_title"],
                    "source_domain": m["source_domain"],
                    "source_type": m["source_type"],
                    "matched_words": 0,
                    "passages": []
                }
            sources_map[s_id]["matched_words"] += m["word_count"]
            sources_map[s_id]["passages"].append(m)

        # Sort sources by matched words descending
        sorted_sources = sorted(sources_map.values(), key=lambda s: s["matched_words"], reverse=True)

        # Assign location IDs (1, 2, 3...) and color schemes
        for idx, src in enumerate(sorted_sources):
            loc_id = idx + 1
            src["location_id"] = loc_id
            src["color"] = SOURCE_PALETTE[(loc_id - 1) % len(SOURCE_PALETTE)]
            src["percentage"] = round((src["matched_words"] / max(1, total_doc_words)) * 100, 2)
            # Tag each passage in this source with the source's location_id and color
            for p in src["passages"]:
                p["location_id"] = loc_id
                p["color"] = src["color"]

        # Total unique matched words and genuine verbatim/near split
        total_matched_words = len(covered_words)
        raw_exact_sum = sum(m.get("exact_word_count", m.get("word_count", 0)) for m in deduped_matches)
        raw_total_sum = max(1, sum(m.get("word_count", 0) for m in deduped_matches))
        exact_matched_words = min(
            total_matched_words,
            int(round(total_matched_words * (raw_exact_sum / raw_total_sum))) if deduped_matches else 0
        )
        near_matched_words = max(0, total_matched_words - exact_matched_words)

        total_excluded_words = len(excluded_word_indices) + short_match_words
        total_unmatched_words = max(0, total_doc_words - total_matched_words - total_excluded_words)

        similarity_percentage = round((total_matched_words / max(1, total_doc_words)) * 100, 2)
        exact_percentage = round((exact_matched_words / max(1, total_doc_words)) * 100, 2)
        near_percentage = max(0.0, round(similarity_percentage - exact_percentage, 2))
        matched_percentage = similarity_percentage
        excluded_percentage = round((total_excluded_words / max(1, total_doc_words)) * 100, 2)
        unmatched_percentage = max(0.0, round(100.0 - matched_percentage - excluded_percentage, 2))

        # 7. Calculate Similarity Band (A: 0-10%, B: 11-40%, C: 41-60%, D: 61-100%)
        if similarity_percentage <= 10.0:
            grade = "A"
            grade_label = "A — Low Overlap (0-10%)"
            grade_color = "#10B981"
        elif similarity_percentage <= 40.0:
            grade = "B"
            grade_label = "B — Moderate Overlap (11-40%)"
            grade_color = "#06B6D4"
        elif similarity_percentage <= 60.0:
            grade = "C"
            grade_label = "C — High Overlap (41-60%)"
            grade_color = "#F59E0B"
        else:
            grade = "D"
            grade_label = "D — Extensive Overlap (61-100%)"
            grade_color = "#EF4444"

        # 8. Source types breakdown
        source_types_count: Dict[str, float] = {}
        for s in sorted_sources:
            stype = s["source_type"]
            source_types_count[stype] = source_types_count.get(stype, 0.0) + s["percentage"]

        source_types_breakdown = [
            {"type": k, "percentage": round(v, 2)}
            for k, v in source_types_count.items()
        ]
        if not source_types_breakdown:
            source_types_breakdown = [
                {"type": "Local Corpus", "percentage": 0.0}
            ]

        # 9. Report content breakdown (Words < 14, Quotes, Matched)
        words_lt_14_pct = round((short_match_words / max(1, total_doc_words)) * 100, 2)
        quotes_pct = round((quotes_word_count / max(1, total_doc_words)) * 100, 2)

        # Sort all matched passages by document order (doc_word_start)
        all_matched_passages = []
        for s in sorted_sources:
            for p in s["passages"]:
                all_matched_passages.append(p)
        all_matched_passages.sort(key=lambda x: x["doc_word_start"])

        excluded_spans_list = [
            {"char_start": s, "char_end": e, "reason": r}
            for s, e, r in sorted(excluded_char_spans, key=lambda x: x[0])
        ]
        annotated_paragraphs = self.build_annotated_paragraphs(
            document_text,
            all_matched_passages,
            excluded_spans_list
        )

        return {
            "similarity_percentage": similarity_percentage,
            "matched_words": total_matched_words,
            "exact_matched_words": exact_matched_words,
            "near_matched_words": near_matched_words,
            "exact_percentage": exact_percentage,
            "near_percentage": near_percentage,
            "total_words": total_doc_words,
            "total_chars": total_doc_chars,
            "grade": grade,
            "grade_label": grade_label,
            "grade_color": grade_color,
            "matched_sources_count": len(sorted_sources),
            "matched_passages_count": len(all_matched_passages),
            "sources": sorted_sources,
            "matched_passages": all_matched_passages,
            "excluded_spans": excluded_spans_list,
            "annotated_paragraphs": annotated_paragraphs,
            "content_composition": {
                "matched_percentage": matched_percentage,
                "unmatched_percentage": unmatched_percentage,
                "excluded_percentage": excluded_percentage,
                "words_lt_14_percentage": words_lt_14_pct,
                "quotes_percentage": quotes_pct
            },
            "source_types": source_types_breakdown,
            "exclusions_applied": {
                "quotes": "Excluded" if exclude_quotes else "Included",
                "references": "Excluded" if exclude_references else "Included",
                "words_less_than_14": "Excluded" if min_words >= 14 else "Included",
                "min_word_threshold": min_words,
                "excluded_sources_count": 0
            },
            "database_selection": {
                "corpus_name": "TextLens Indexed Local Corpus",
                "corpus_documents_count": len(self.corpus),
                "language": "English",
                "student_papers": "Yes",
                "journals_publishers": "Yes",
                "internet_web": "Local Corpus Mirror",
                "institutional_repository": "Yes",
                "coverage_notice": "Compares document text shingles against indexed reference corpus documents configured in TextLens."
            }
        }

    @staticmethod
    def build_annotated_paragraphs(
        document_text: str,
        matched_passages: Optional[List[Dict[str, Any]]] = None,
        excluded_spans: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """
        Builds paragraph-by-paragraph segments across the full original document,
        interleaving normal text, non-overlapping matched spans, and excluded spans.
        """
        if not document_text or not document_text.strip():
            return []

        passages = matched_passages or []
        excluded = excluded_spans or []
        doc_len = len(document_text)

        # Resolve ordered non-overlapping match intervals
        raw_intervals: List[Tuple[int, int, str, Dict[str, Any]]] = []
        for idx, m in enumerate(passages):
            cs = m.get("char_start")
            ce = m.get("char_end")
            if not (isinstance(cs, int) and isinstance(ce, int) and 0 <= cs < ce <= doc_len):
                snippet = (m.get("matched_text") or "").strip()
                if snippet:
                    found = document_text.lower().find(snippet.lower())
                    if found != -1:
                        cs, ce = found, found + len(snippet)
                    else:
                        continue
                else:
                    continue
            raw_intervals.append((cs, ce, "match", {**m, "passage_index": idx}))

        raw_intervals.sort(key=lambda x: (x[0], -(x[1] - x[0])))

        spans: List[Tuple[int, int, str, Dict[str, Any]]] = []
        cursor = 0
        for cs, ce, kind, meta in raw_intervals:
            s = max(cs, cursor)
            if s < ce:
                spans.append((s, ce, kind, meta))
                cursor = ce

        # Add excluded spans only in gaps between matched intervals
        resolved_excluded: List[Tuple[int, int, str, Dict[str, Any]]] = []
        for ex in excluded:
            es = ex.get("char_start")
            ee = ex.get("char_end")
            if not (isinstance(es, int) and isinstance(ee, int) and 0 <= es < ee <= doc_len):
                continue
            cur = es
            for ms, me, _, _ in spans:
                if me <= cur:
                    continue
                if ms >= ee:
                    break
                if cur < ms:
                    resolved_excluded.append((cur, ms, "excluded", {"reason": ex.get("reason", "excluded")}))
                cur = max(cur, me)
            if cur < ee:
                resolved_excluded.append((cur, ee, "excluded", {"reason": ex.get("reason", "excluded")}))

        all_spans = sorted(spans + resolved_excluded, key=lambda x: x[0])

        # Split document into paragraphs preserving exact char offsets
        paragraphs_offsets: List[Tuple[int, int]] = []
        last_end = 0
        for sep in re.finditer(r'(?:\r?\n\s*\r?\n)+', document_text):
            if sep.start() > last_end and document_text[last_end:sep.start()].strip():
                paragraphs_offsets.append((last_end, sep.start()))
            last_end = sep.end()
        if last_end < doc_len and document_text[last_end:doc_len].strip():
            paragraphs_offsets.append((last_end, doc_len))

        result: List[Dict[str, Any]] = []
        span_idx = 0
        num_spans = len(all_spans)

        for p_idx, (p_start, p_end) in enumerate(paragraphs_offsets, start=1):
            segments: List[Dict[str, Any]] = []
            cur = p_start

            while span_idx < num_spans and all_spans[span_idx][1] <= p_start:
                span_idx += 1

            scan = span_idx
            while scan < num_spans and all_spans[scan][0] < p_end:
                sp_s, sp_e, kind, meta = all_spans[scan]
                ov_s = max(p_start, sp_s)
                ov_e = min(p_end, sp_e)
                if cur < ov_s:
                    segments.append({
                        "type": "text",
                        "text": document_text[cur:ov_s]
                    })
                if ov_s < ov_e:
                    if kind == "match":
                        loc_id = meta.get("location_id", 1)
                        color = meta.get("color") or SOURCE_PALETTE[(loc_id - 1) % len(SOURCE_PALETTE)]
                        segments.append({
                            "type": "match",
                            "text": document_text[ov_s:ov_e],
                            "location_id": loc_id,
                            "passage_index": meta.get("passage_index", 0),
                            "source_id": meta.get("source_id", ""),
                            "source_title": meta.get("source_title", "Indexed Source"),
                            "source_domain": meta.get("source_domain", ""),
                            "source_type": meta.get("source_type", "Publication"),
                            "source_matched_text": meta.get("source_matched_text", ""),
                            "word_count": meta.get("word_count", 0),
                            "color": color,
                            "is_continuation": ov_s > sp_s
                        })
                    else:
                        segments.append({
                            "type": "excluded",
                            "text": document_text[ov_s:ov_e],
                            "reason": meta.get("reason", "excluded")
                        })
                cur = max(cur, ov_e)
                scan += 1

            if cur < p_end:
                segments.append({
                    "type": "text",
                    "text": document_text[cur:p_end]
                })

            if segments:
                result.append({
                    "index": p_idx,
                    "segments": segments
                })

        return result

    @staticmethod
    def _merge_word_ranges(
        ranges: List[Tuple[int, int, int, int]]
    ) -> List[Tuple[int, int, int, int]]:
        """Merges contiguous or closely overlapping matches within a single source."""
        if not ranges:
            return []
        sorted_r = sorted(ranges, key=lambda x: x[0])
        merged = [sorted_r[0]]
        for curr in sorted_r[1:]:
            prev_ds, prev_de, prev_cs, prev_ce = merged[-1]
            curr_ds, curr_de, curr_cs, curr_ce = curr
            # If gap between matches is small (<= 3 words), merge them
            if curr_ds <= prev_de + 3:
                new_de = max(prev_de, curr_de)
                new_ce = max(prev_ce, curr_ce)
                merged[-1] = (prev_ds, new_de, prev_cs, new_ce)
            else:
                merged.append(curr)
        return merged

    def _empty_result(self, total_words: int, total_chars: int, opts: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "similarity_percentage": 0.0,
            "matched_words": 0,
            "exact_matched_words": 0,
            "near_matched_words": 0,
            "exact_percentage": 0.0,
            "near_percentage": 0.0,
            "total_words": total_words,
            "total_chars": total_chars,
            "grade": "A",
            "grade_label": "A — Low Overlap (0-10%)",
            "grade_color": "#10B981",
            "matched_sources_count": 0,
            "matched_passages_count": 0,
            "sources": [],
            "matched_passages": [],
            "excluded_spans": [],
            "annotated_paragraphs": [],
            "content_composition": {
                "matched_percentage": 0.0,
                "unmatched_percentage": 100.0,
                "excluded_percentage": 0.0,
                "words_lt_14_percentage": 0.0,
                "quotes_percentage": 0.0
            },
            "source_types": [{"type": "Local Corpus", "percentage": 0.0}],
            "exclusions_applied": {
                "quotes": "Excluded",
                "references": "Excluded",
                "words_less_than_14": "Excluded",
                "min_word_threshold": opts.get("min_words", 14),
                "excluded_sources_count": 0
            },
            "database_selection": {
                "corpus_name": "TextLens Indexed Local Corpus",
                "corpus_documents_count": len(self.corpus),
                "language": "English",
                "student_papers": "Yes",
                "journals_publishers": "Yes",
                "internet_web": "Local Corpus Mirror",
                "institutional_repository": "Yes",
                "coverage_notice": "Compares document text shingles against indexed reference corpus documents configured in TextLens."
            }
        }
