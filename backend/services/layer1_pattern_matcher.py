# backend/services/layer1_pattern_matcher.py

import re
import json
from dataclasses import dataclass, field
from typing import List

@dataclass
class PatternFinding:
    """
    Represents one type of sensitive item found in the document.
    Each finding tracks what was found, how dangerous it is,
    and how many times it appeared.
    """
    entity_type: str      # e.g. "Passport Number"
    category: str         # e.g. "identity"
    matched_text: str     # Masked version for safe display
    base_score: int       # Raw danger score (0-100)
    position: int         # Where in the document it first appeared
    count: int = 1        # How many times this type was found


class Layer1PatternMatcher:
    """
    The Rule Follower — fast, reliable, but has no understanding of context.
    It simply asks: 'Does this text match a known dangerous pattern?'
    """

    def __init__(self, keywords_path: str):
        with open(keywords_path, "r") as f:
            self.config = json.load(f)

    def analyze(self, text: str) -> List[PatternFinding]:
        """
        Runs all regex patterns and keyword searches.
        Returns deduplicated findings with counts.
        """
        findings = []
        findings.extend(self._match_regex_patterns(text))
        findings.extend(self._match_keywords(text))
        return self._deduplicate_and_count(findings)

    def _match_regex_patterns(self, text: str) -> List[PatternFinding]:
        findings = []
        for pattern_config in self.config["patterns"]:
            try:
                matches = list(re.finditer(
                    pattern_config["regex"], text, re.IGNORECASE
                ))
                for match in matches:
                    findings.append(PatternFinding(
                        entity_type=pattern_config["name"],
                        category=pattern_config["category"],
                        matched_text=self._mask(match.group()),
                        base_score=pattern_config["base_score"],
                        position=match.start()
                    ))
            except re.error:
                # If a regex pattern is malformed, skip it gracefully
                continue
        return findings

    def _match_keywords(self, text: str) -> List[PatternFinding]:
        findings = []
        text_lower = text.lower()

        for kw_config in self.config["keywords"]:
            word = kw_config["word"].lower()
            start = 0
            while True:
                pos = text_lower.find(word, start)
                if pos == -1:
                    break
                findings.append(PatternFinding(
                    entity_type=kw_config["word"].title(),
                    category=kw_config["category"],
                    matched_text=kw_config["word"],
                    base_score=kw_config["base_score"],
                    position=pos
                ))
                start = pos + len(word)
        return findings

    def _mask(self, text: str) -> str:
        """
        Masks sensitive values so raw PII never appears in API responses or logs.
        Example: '1234567890123456' becomes '1234 ******** 3456'
        """
        if len(text) <= 4:
            return "****"
        if len(text) <= 8:
            return text[:2] + "*" * (len(text) - 2)
        return text[:4] + "*" * (len(text) - 8) + text[-4:]

    def _deduplicate_and_count(self, findings: List[PatternFinding]) -> List[PatternFinding]:
        """
        Instead of returning 100 separate passport findings, we return
        one finding with count=100. This makes Layer 3 scoring cleaner.
        """
        merged = {}
        for finding in findings:
            key = finding.entity_type
            if key in merged:
                merged[key].count += 1
            else:
                merged[key] = finding
        return list(merged.values())
    