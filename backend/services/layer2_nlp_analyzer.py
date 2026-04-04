"""
Layer 2 — Advanced NLP Analyzer (spaCy + BERT + BART)

Five-stage pipeline:
  1. spaCy NER        — fast entity detection (names, orgs, locations, money)
  2. BERT NER         — transformer-grade entity detection catches what spaCy misses
  3. BART zero-shot   — sentence-level sensitivity classification
  4. Co-reference merge — combine duplicate entities across models
  5. Relationship detection — detect PII pairs that together are more dangerous

Models used:
  - en_core_web_lg                          (spaCy large)
  - dslim/bert-base-NER                     (BERT fine-tuned on NER)
  - facebook/bart-large-mnli               (zero-shot classification)
"""

import re
import logging
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Set
from .layer1_pattern_matcher import PatternFinding

logger = logging.getLogger(__name__)


@dataclass
class NLPFinding:
    entity_type: str
    category: str
    matched_text: str
    base_score: int
    context_score: float       # 0.0–1.0 from BART
    final_score: float         # filled by Layer 3
    context_snippet: str
    count: int = 1
    source: str = "layer1"     # "layer1" | "spacy" | "bert" | "relationship"


# ── False-positive guard lists ────────────────────────────────────────────────
_PERSON_STOPWORDS: Set[str] = {
    "pdpa", "gdpr", "hipaa", "iso", "act", "board", "committee", "division",
    "department", "team", "group", "unit", "ministry", "authority", "institute",
    "university", "college", "hospital", "clinic", "ltd", "plc", "inc", "llc",
    "corp", "foundation", "council", "bureau", "agency", "office", "center",
    "centre", "lanka", "india", "singapore", "malaysia", "policy", "procedure",
}
_ORG_STOPWORDS: Set[str] = {
    "the", "a", "an", "and", "or", "for", "of", "in", "on", "at", "by",
}
_PHONE_RE    = re.compile(r'^\+?[\d\s\-().]{7,20}$')
_NUMERIC_RE  = re.compile(r'^[\d\s\-+().]+$')
_URL_RE      = re.compile(r'https?://')
_ALLCAPS_RE  = re.compile(r'^[A-Z\s]+$')

# BERT NER label → (entity_type, category, base_score)
_BERT_LABEL_MAP: Dict[str, Tuple[str, str, int]] = {
    "PER":  ("Person Name",        "identity",  58),
    "ORG":  ("Organization Name",  "corporate", 32),
    "LOC":  ("Physical Location",  "personal",  42),
    "MISC": ("Miscellaneous Entity","personal", 28),
}

# spaCy NER label → (entity_type, category, base_score)
_SPACY_LABEL_MAP: Dict[str, Tuple[str, str, int]] = {
    "PERSON":   ("Person Name",       "identity",  55),
    "MONEY":    ("Monetary Value",    "financial", 62),
    "ORG":      ("Organization Name", "corporate", 30),
    "GPE":      ("Location/Country",  "personal",  36),
    "LOC":      ("Physical Location", "personal",  40),
    "DATE":     ("Date Reference",    "personal",  26),
    "NORP":     ("Nationality/Group", "personal",  32),
    "FAC":      ("Facility/Address",  "personal",  40),
    "CARDINAL": ("Numeric Value",     "personal",  22),
}

# PII combination pairs that raise risk significantly when both appear
_HIGH_RISK_COMBOS: List[Tuple[str, str, str, int]] = [
    # (category_a, category_b, relationship_label, bonus_score)
    ("identity",  "financial",   "Identity + Financial PII combo",     18),
    ("identity",  "health",      "Identity + Health records combo",     22),
    ("identity",  "personal",    "Full identity profile combo",         14),
    ("financial", "health",      "Financial + Medical data combo",      20),
    ("identity",  "legal",       "Identity + Legal record combo",       20),
    ("security",  "identity",    "Credentials + Identity combo",        25),
    ("security",  "financial",   "Credentials + Financial combo",       24),
    ("personal",  "health",      "Contact + Medical data combo",        16),
]

_SENSITIVITY_LABELS = [
    "contains personal private sensitive information",
    "contains general public non-sensitive information",
]
_MIN_SENTENCE_LEN = 14
_MAX_BART_SENTENCES = 90
_BART_BATCH_SIZE = 8
_NEUTRAL_SCORE = 0.50


class Layer2NLPAnalyzer:

    def __init__(self):
        import spacy
        from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification

        # ── spaCy large ───────────────────────────────────────────────────────
        logger.info("Loading spaCy en_core_web_lg …")
        self.nlp = spacy.load("en_core_web_lg")

        # ── BERT NER (dslim/bert-base-NER) ────────────────────────────────────
        logger.info("Loading BERT NER model (dslim/bert-base-NER) …")
        self.bert_ner = pipeline(
            "ner",
            model="dslim/bert-base-NER",
            aggregation_strategy="simple",
            device=-1,
        )

        # ── BART zero-shot classifier ─────────────────────────────────────────
        logger.info("Loading BART zero-shot classifier …")
        self.bart = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=-1,
        )

        logger.info("Layer 2 fully loaded — spaCy + BERT NER + BART.")

    # ═════════════════════════════════════════════════════════════════════════
    # PUBLIC API
    # ═════════════════════════════════════════════════════════════════════════

    def analyze(
        self,
        text: str,
        layer1_findings: List[PatternFinding],
        document_type: str = "unknown",
    ) -> List[NLPFinding]:
        """
        Returns NLPFindings with context_score set.
        final_score is left 0.0 — Layer 3 fills it.
        """
        # 1 — Segment text into sentences
        sentences = self._segment(text)

        # 2 — Batch-score all sentences with BART (single large call)
        score_map = self._bart_batch_score(sentences)

        # 3 — Enrich Layer 1 findings
        l1_entity_types: Set[str] = {f.entity_type.lower() for f in layer1_findings}
        results: List[NLPFinding] = []
        for finding in layer1_findings:
            sentence = self._sentence_for(finding.position, text, sentences)
            ctx = score_map.get(sentence, _NEUTRAL_SCORE)
            results.append(NLPFinding(
                entity_type=finding.entity_type,
                category=finding.category,
                matched_text=finding.matched_text,
                base_score=finding.base_score,
                context_score=ctx,
                final_score=0.0,
                context_snippet=sentence[:300],
                count=finding.count,
                source="layer1",
            ))

        # 4 — spaCy NER pass
        spacy_findings = self._spacy_ner(text, sentences, score_map, l1_entity_types)
        results.extend(spacy_findings)

        # 5 — BERT NER pass (catches names spaCy misses)
        bert_findings = self._bert_ner(text, sentences, score_map, l1_entity_types)
        results.extend(bert_findings)

        # 6 — Deduplicate across all three sources
        results = self._merge_findings(results)

        # 7 — Detect dangerous PII combinations
        combo_findings = self._detect_pii_combos(results)
        results.extend(combo_findings)

        return results

    # ═════════════════════════════════════════════════════════════════════════
    # SENTENCE SEGMENTATION
    # ═════════════════════════════════════════════════════════════════════════

    def _segment(self, text: str) -> List[str]:
        """spaCy sentence segmentation on first 70k chars."""
        doc = self.nlp(text[:70_000])
        return [s.text.strip() for s in doc.sents if len(s.text.strip()) > 4]

    # ═════════════════════════════════════════════════════════════════════════
    # BART BATCH SCORING
    # ═════════════════════════════════════════════════════════════════════════

    def _bart_batch_score(self, sentences: List[str]) -> Dict[str, float]:
        """
        Score all unique sentences in parallel batches.
        Returns {sentence_text: sensitivity_score (0-1)}.
        Prioritises longer sentences (more information-dense).
        """
        candidates = sorted(
            {s for s in sentences if len(s.strip()) >= _MIN_SENTENCE_LEN},
            key=len,
            reverse=True,
        )[:_MAX_BART_SENTENCES]

        if not candidates:
            return {}

        score_map: Dict[str, float] = {}
        try:
            for i in range(0, len(candidates), _BART_BATCH_SIZE):
                batch = candidates[i: i + _BART_BATCH_SIZE]
                truncated = [s[:512] for s in batch]
                results = self.bart(
                    truncated,
                    candidate_labels=_SENSITIVITY_LABELS,
                    multi_label=False,
                    batch_size=_BART_BATCH_SIZE,
                )
                if isinstance(results, dict):
                    results = [results]
                sensitive_label = _SENSITIVITY_LABELS[0]
                for sentence, result in zip(batch, results):
                    idx = result["labels"].index(sensitive_label)
                    score_map[sentence] = result["scores"][idx]
        except Exception as e:
            logger.error(f"BART batch scoring error: {e}")
        return score_map

    # ═════════════════════════════════════════════════════════════════════════
    # spaCy NER
    # ═════════════════════════════════════════════════════════════════════════

    def _spacy_ner(
        self,
        text: str,
        sentences: List[str],
        score_map: Dict[str, float],
        already_found: Set[str],
    ) -> List[NLPFinding]:
        doc = self.nlp(text[:70_000])
        groups: Dict[str, NLPFinding] = {}

        for ent in doc.ents:
            if ent.label_ not in _SPACY_LABEL_MAP:
                continue
            raw = ent.text.strip()
            if not self._is_valid_entity(raw, ent.label_):
                continue

            name, category, base_score = _SPACY_LABEL_MAP[ent.label_]
            entity_type = f"{name} (spaCy)"

            sentence = self._ner_sentence(raw, sentences)
            ctx = score_map.get(sentence, _NEUTRAL_SCORE)

            key = f"SPACY_{ent.label_}"
            if key in groups:
                groups[key].count += 1
                if ctx > groups[key].context_score:
                    groups[key].context_score = ctx
                    groups[key].context_snippet = sentence[:300]
            else:
                groups[key] = NLPFinding(
                    entity_type=entity_type,
                    category=category,
                    matched_text=raw[:50],
                    base_score=base_score,
                    context_score=ctx,
                    final_score=0.0,
                    context_snippet=sentence[:300],
                    source="spacy",
                )

        return list(groups.values())

    # ═════════════════════════════════════════════════════════════════════════
    # BERT NER
    # ═════════════════════════════════════════════════════════════════════════

    def _bert_ner(
        self,
        text: str,
        sentences: List[str],
        score_map: Dict[str, float],
        already_found: Set[str],
    ) -> List[NLPFinding]:
        """
        Run BERT NER on the document in 512-token chunks.
        BERT catches names, organisations, and locations that spaCy misses,
        especially in non-standard formatting common in scanned documents.
        """
        groups: Dict[str, NLPFinding] = {}
        chunk_size = 400  # chars per chunk (conservative — BERT tokenises sub-word)
        chunks = [text[i: i + chunk_size] for i in range(0, min(len(text), 60_000), chunk_size)]

        try:
            for chunk in chunks:
                if not chunk.strip():
                    continue
                entities = self.bert_ner(chunk)
                for ent in entities:
                    label = ent.get("entity_group", "")
                    if label not in _BERT_LABEL_MAP:
                        continue
                    raw = ent.get("word", "").strip()
                    if not raw or len(raw) < 2:
                        continue
                    if not self._is_valid_entity(raw, label):
                        continue
                    # Skip if score confidence is too low
                    if ent.get("score", 0) < 0.70:
                        continue

                    name, category, base_score = _BERT_LABEL_MAP[label]
                    entity_type = f"{name} (BERT)"

                    sentence = self._ner_sentence(raw, sentences)
                    ctx = score_map.get(sentence, _NEUTRAL_SCORE)

                    key = f"BERT_{label}"
                    if key in groups:
                        groups[key].count += 1
                        if ctx > groups[key].context_score:
                            groups[key].context_score = ctx
                            groups[key].context_snippet = sentence[:300]
                    else:
                        groups[key] = NLPFinding(
                            entity_type=entity_type,
                            category=category,
                            matched_text=raw[:50],
                            base_score=base_score,
                            context_score=ctx,
                            final_score=0.0,
                            context_snippet=sentence[:300],
                            source="bert",
                        )
        except Exception as e:
            logger.error(f"BERT NER error: {e}")

        return list(groups.values())

    # ═════════════════════════════════════════════════════════════════════════
    # PII COMBINATION DETECTION
    # ═════════════════════════════════════════════════════════════════════════

    def _detect_pii_combos(self, findings: List[NLPFinding]) -> List[NLPFinding]:
        """
        When multiple categories of PII are present together, the combined risk
        is greater than the sum of parts. A name + address + medical condition
        is a complete profile — far more dangerous than any single field alone.
        Add synthetic findings to represent this elevated combined risk.
        """
        present_categories = {f.category for f in findings}
        combos: List[NLPFinding] = []

        for cat_a, cat_b, label, bonus in _HIGH_RISK_COMBOS:
            if cat_a in present_categories and cat_b in present_categories:
                # Highest context score among contributing findings
                related = [f for f in findings if f.category in (cat_a, cat_b)]
                max_ctx = max((f.context_score for f in related), default=0.7)

                combos.append(NLPFinding(
                    entity_type=label,
                    category="combination",
                    matched_text="[multiple fields]",
                    base_score=bonus,
                    context_score=max_ctx,
                    final_score=0.0,
                    context_snippet=f"Document contains both {cat_a} and {cat_b} data.",
                    count=1,
                    source="relationship",
                ))

        return combos

    # ═════════════════════════════════════════════════════════════════════════
    # DEDUPLICATION
    # ═════════════════════════════════════════════════════════════════════════

    def _merge_findings(self, findings: List[NLPFinding]) -> List[NLPFinding]:
        """
        Merge findings that represent the same underlying entity type.
        Keep the version with the highest context_score.
        spaCy/BERT findings for "Person Name" are unified — we only want one entry.
        """
        canonical: Dict[str, NLPFinding] = {}
        for f in findings:
            # Normalise key: strip source suffix for comparison
            base_type = f.entity_type.split(" (")[0].lower().strip()
            key = f"{f.category}::{base_type}"
            if key not in canonical:
                canonical[key] = f
            else:
                existing = canonical[key]
                # Keep higher context score; accumulate count
                if f.context_score > existing.context_score:
                    canonical[key] = NLPFinding(
                        entity_type=existing.entity_type,
                        category=existing.category,
                        matched_text=existing.matched_text,
                        base_score=max(existing.base_score, f.base_score),
                        context_score=f.context_score,
                        final_score=0.0,
                        context_snippet=f.context_snippet,
                        count=existing.count + f.count,
                        source=existing.source,
                    )
                else:
                    existing.count += f.count

        return list(canonical.values())

    # ═════════════════════════════════════════════════════════════════════════
    # HELPERS
    # ═════════════════════════════════════════════════════════════════════════

    def _is_valid_entity(self, text: str, label: str) -> bool:
        """Filter out common false positives."""
        if not text or len(text) < 2:
            return False
        lower = text.lower()

        if label in ("PERSON", "PER"):
            words = set(lower.split())
            if words & _PERSON_STOPWORDS:
                return False
            if len(text.split()) > 6:          # too long to be a name
                return False
            if _NUMERIC_RE.match(text):
                return False
            if _ALLCAPS_RE.match(text) and len(text) > 4:  # acronym
                return False
            if _URL_RE.search(text):
                return False

        if label in ("MONEY", "CARDINAL"):
            if _PHONE_RE.match(text):           # phone masquerading as money
                return False
            if _NUMERIC_RE.match(text) and len(text.replace(" ", "")) > 12:
                return False

        if label in ("ORG",):
            words = set(lower.split())
            if words.issubset(_ORG_STOPWORDS):
                return False
            if len(text) < 3:
                return False

        if label in ("GPE", "LOC"):
            if _URL_RE.search(text):
                return False

        return True

    def _sentence_for(self, position: int, full_text: str, sentences: List[str]) -> str:
        cumulative = 0
        for s in sentences:
            cumulative += len(s) + 1
            if cumulative >= position:
                return s
        return sentences[-1] if sentences else ""

    def _ner_sentence(self, entity_text: str, sentences: List[str]) -> str:
        for s in sentences:
            if entity_text in s:
                return s
        return entity_text