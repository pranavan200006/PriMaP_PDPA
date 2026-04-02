# backend/services/layer2_nlp_analyzer.py

import spacy
from transformers import pipeline
from dataclasses import dataclass
from typing import List, Optional
from .layer1_pattern_matcher import PatternFinding

@dataclass
class NLPFinding:
    """
    An enriched version of PatternFinding — it has all the same fields
    but adds context_score (how confident NLP is this is truly sensitive)
    and context_snippet (the sentence it appeared in, for display).
    """
    entity_type: str
    category: str
    matched_text: str
    base_score: int
    context_score: float      # 0.0 to 1.0 from BART model
    final_score: float        # base_score × context_score (calculated in Layer 3)
    context_snippet: str      # The sentence where it was found
    count: int = 1


class Layer2NLPAnalyzer:
    """
    The Language Expert — understands context, not just patterns.
    Uses two AI models:
    1. spaCy (NER): Finds unnamed entities like full names, money amounts
    2. BART (Zero-shot): Judges whether a sentence is truly sensitive in context
    """

    def __init__(self):
        print("Loading spaCy model... (first time may take 30 seconds)")
        # en_core_web_lg is the large English model — more accurate than 'sm'
        self.nlp = spacy.load("en_core_web_lg")

        print("Loading BART context classifier... (may take 1-2 minutes)")
        # Zero-shot classification means we can give it ANY labels in plain English
        # and it will figure out which label fits best — no custom training needed.
        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=-1  # -1 means use CPU. Change to 0 if you have a GPU.
        )

        # These are the two options we give BART for every sentence.
        # It picks whichever fits best and gives us a confidence score.
        self.sensitivity_labels = [
            "contains personal private sensitive information",
            "contains general public non-sensitive information"
        ]

        # NER entity types that matter for sensitivity, mapped to our scoring system
        self.ner_score_map = {
            "PERSON": ("Person Name",       "identity",  55),
            "MONEY":  ("Monetary Value",    "financial", 60),
            "ORG":    ("Organization Name", "corporate", 30),
            "GPE":    ("Location/Address",  "personal",  35),
            "DATE":   ("Date Reference",    "personal",  25),
            "NORP":   ("Nationality/Group", "personal",  30),
        }

        print("All NLP models loaded successfully.")

    def analyze(self, text: str, layer1_findings: List[PatternFinding]) -> List[NLPFinding]:
        """
        Main entry point for Layer 2.
        Takes Layer 1 findings and makes them smarter by adding context scores.
        Also adds NER-discovered entities that regex missed.
        """
        # Split document into sentences for context analysis
        sentences = self._get_sentences(text)

        nlp_findings = []

        # Step 1: Enrich every Layer 1 finding with a context score
        for finding in layer1_findings:
            # Find the sentence that contains this finding
            sentence = self._find_relevant_sentence(finding.position, text, sentences)
            # Ask BART: is this sentence truly sensitive?
            context_score = self._score_context(sentence)

            nlp_findings.append(NLPFinding(
                entity_type=finding.entity_type,
                category=finding.category,
                matched_text=finding.matched_text,
                base_score=finding.base_score,
                context_score=context_score,
                final_score=0.0,  # Will be calculated in Layer 3
                context_snippet=sentence[:300],
                count=finding.count
            ))

        # Step 2: Add NER findings for entities regex cannot catch (e.g., names)
        ner_findings = self._run_ner(text, sentences)
        nlp_findings.extend(ner_findings)

        return nlp_findings

    def _get_sentences(self, text: str) -> List[str]:
        """
        Uses spaCy's sentence boundary detector.
        Much smarter than splitting on '.' because it understands
        that 'Dr. Smith' is not two sentences.
        We limit to 50,000 characters to prevent memory issues with huge files.
        """
        doc = self.nlp(text[:50000])
        return [sent.text.strip() for sent in doc.sents if sent.text.strip()]

    def _find_relevant_sentence(self, position: int, full_text: str, sentences: List[str]) -> str:
        """
        Finds which sentence a finding at a given character position belongs to.
        We walk through sentences accumulating character counts until we
        pass the position — at that point, the current sentence is the one.
        """
        cumulative = 0
        for sentence in sentences:
            cumulative += len(sentence) + 1  # +1 for the newline/space between sentences
            if cumulative >= position:
                return sentence
        # If position is beyond all sentences, return the last sentence
        return sentences[-1] if sentences else ""

    def _score_context(self, sentence: str) -> float:
        """
        The core intelligence of Layer 2.

        Sends a sentence to Facebook's BART model and asks:
        'Does this contain personal private sensitive information, 
         OR general public non-sensitive information?'

        BART returns a confidence score for each label.
        We use the 'private sensitive' confidence as our context score.

        Examples of what this achieves:
        - "Patient Ali has been diagnosed with HIV" → 0.94 (very sensitive)
        - "HIV is a global health challenge" → 0.08 (not sensitive — it's a fact)
        - "Account No: 123456789 belongs to Sarah" → 0.97 (very sensitive)
        - "Please enter your account number below" → 0.11 (instruction, not PII)
        """
        if not sentence or len(sentence.strip()) < 10:
            return 0.5  # Neutral default for very short or empty sentences

        try:
            result = self.classifier(
                sentence[:512],  # BERT-based models have a 512 token limit
                candidate_labels=self.sensitivity_labels,
                multi_label=False  # We want exactly one winner
            )
            # Find the index of our 'sensitive' label and return its score
            sensitive_label = "contains personal private sensitive information"
            idx = result["labels"].index(sensitive_label)
            return result["scores"][idx]

        except Exception as e:
            print(f"Context scoring failed for sentence: {str(e)[:100]}")
            return 0.5  # Safe neutral fallback

    def _run_ner(self, text: str, sentences: List[str]) -> List[NLPFinding]:
        """
        Runs spaCy's Named Entity Recognizer to find sensitive entities
        that regex cannot catch — primarily human names and monetary values.

        A regex can match 'A1234567' as a passport number, but it cannot
        know that 'Muhammad Perera' is a real person's name. NER can.
        """
        doc = self.nlp(text[:50000])
        entity_groups = {}  # Group by entity type to count occurrences

        for ent in doc.ents:
            if ent.label_ not in self.ner_score_map:
                continue

            name, category, base_score = self.ner_score_map[ent.label_]

            # Find the sentence containing this entity
            sentence = self._get_ner_sentence(ent.text, sentences)
            context_score = self._score_context(sentence)

            key = f"NER_{ent.label_}"
            if key in entity_groups:
                entity_groups[key].count += 1
            else:
                entity_groups[key] = NLPFinding(
                    entity_type=f"{name} (Auto-detected)",
                    category=category,
                    matched_text=ent.text[:30],
                    base_score=base_score,
                    context_score=context_score,
                    final_score=0.0,
                    context_snippet=sentence[:300]
                )

        return list(entity_groups.values())

    def _get_ner_sentence(self, entity_text: str, sentences: List[str]) -> str:
        """Finds which sentence contains a particular named entity."""
        for sentence in sentences:
            if entity_text in sentence:
                return sentence
        return entity_text  # Fallback: use the entity text itself as context