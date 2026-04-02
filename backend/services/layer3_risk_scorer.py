# backend/services/layer3_risk_scorer.py

import math
from dataclasses import dataclass
from typing import List, Dict, Optional
from .layer2_nlp_analyzer import NLPFinding

@dataclass
class RiskReport:
    total_score: float
    sensitivity_level: str        # "LOW", "MEDIUM", or "HIGH"
    color_code: str               # Hex color for the React UI
    summary: str
    recommendations: List[str]
    breakdown: Dict               # Score per category
    top_findings: List[NLPFinding]
    data_breach_alert: Optional[str]  # Special warning for data dumps
    total_findings_count: int


class Layer3RiskScorer:
    """
    The Decision Maker — takes all enriched findings and produces
    a single, defensible risk score using three principles:
    1. Highest severity anchors the score
    2. Frequency scales differently for high vs low risk items
    3. Category diversity increases the overall risk
    """

    # How much each category contributes to the total risk.
    # These weights reflect real-world cybersecurity threat modeling.
    CATEGORY_WEIGHTS = {
        "financial":      1.00,
        "identity":       0.95,
        "health":         0.90,
        "security":       0.88,
        "classification": 0.80,
        "personal":       0.60,
        "technical":      0.40,
        "corporate":      0.30,
    }

    # How many occurrences of a HIGH-risk item triggers a breach alert
    DATA_BREACH_THRESHOLD = 10

    def calculate(self, nlp_findings: List[NLPFinding]) -> RiskReport:

        if not nlp_findings:
            return self._build_report(0.0, [], {}, None)

        # Filter out findings where NLP determined context is NOT sensitive.
        # If BART is less than 30% confident something is sensitive,
        # we trust that judgment and ignore the finding.
        meaningful = [f for f in nlp_findings if f.context_score >= 0.3]

        if not meaningful:
            return self._build_report(2.0, [], {}, None)

        # --- Score every finding using threshold-based frequency scaling ---
        for finding in meaningful:
            category_weight = self.CATEGORY_WEIGHTS.get(finding.category, 0.5)
            frequency_multiplier = self._get_frequency_multiplier(
                finding.base_score, finding.count
            )
            # The complete formula combining all four factors
            finding.final_score = (
                finding.base_score
                * finding.context_score    # NLP confidence (0 to 1)
                * category_weight          # Category danger weight
                * frequency_multiplier     # Smart frequency scaling
            )

        # Sort by final score — highest danger first
        meaningful.sort(key=lambda f: f.final_score, reverse=True)

        # --- Apply the three-principle aggregation ---

        # Principle 1: The single most dangerous finding anchors the score
        max_score = meaningful[0].final_score

        # Principle 2: Each additional finding contributes less than the previous
        # This prevents 50 low-risk findings from burying one critical finding
        additional = sum(
            f.final_score * (1 / (i + 2))
            for i, f in enumerate(meaningful[1:])
        )

        # Principle 3: If multiple DIFFERENT categories are present, add a bonus
        # (a document with financial + health + identity data is far more dangerous
        # than one with only financial data — it paints a complete picture of a person)
        unique_categories = set(f.category for f in meaningful)
        diversity_bonus = (len(unique_categories) - 1) * 3  # +3 per extra category

        # Combine and normalize to 0-100
        raw = max_score + (additional * 0.3) + diversity_bonus
        final_score = round(min(100.0, max(0.0, raw)), 1)

        # --- Check for data breach pattern ---
        breach_alert = self._check_data_breach(meaningful)

        # --- Build category breakdown for the dashboard ---
        breakdown = self._build_breakdown(meaningful)

        return self._build_report(final_score, meaningful[:5], breakdown, breach_alert)

    def _get_frequency_multiplier(self, base_score: int, count: int) -> float:
        """
        The improved threshold-based scaling that treats high-risk and
        low-risk repeated findings very differently.

        HIGH RISK (passports, credit cards): More occurrences = genuinely more dangerous.
                                             Score escalates with count.
        MEDIUM RISK (salary, health keywords): Moderate growth, square root curve.
        LOW RISK (emails, phone numbers): Diminishing returns, logarithmic curve.
        """
        if count <= 1:
            return 1.0  # Single occurrence always gets base multiplier

        if base_score >= 75:
            # Escalating returns for high-risk items.
            # 100 passports is exponentially more alarming than 1 passport.
            # log component: steady growth | linear component: keeps escalating at high counts
            multiplier = 1 + (0.15 * math.log1p(count - 1)) + (0.005 * (count - 1))
            return min(3.0, multiplier)  # Hard cap at 3x to prevent absurd scores

        elif base_score >= 45:
            # Square root scaling for medium risk — grows, but slows down
            multiplier = 1 + (0.1 * math.sqrt(count - 1))
            return min(2.5, multiplier)

        else:
            # Original diminishing returns for low risk items
            multiplier = 1 + (0.1 * math.log1p(count - 1))
            return min(1.5, multiplier)  # Low risk stays low even at high counts

    def _check_data_breach(self, findings: List[NLPFinding]) -> Optional[str]:
        """
        Checks if any high-risk entity appears so many times that the document
        looks like a data dump rather than a personal file.
        This is a critical cybersecurity signal beyond just 'sensitive'.
        """
        for finding in findings:
            if finding.base_score >= 75 and finding.count > self.DATA_BREACH_THRESHOLD:
                return (
                    f"⚠️ POTENTIAL DATA BREACH ARTIFACT DETECTED: "
                    f"'{finding.entity_type}' appears {finding.count} times. "
                    f"No legitimate personal document contains this many high-risk identifiers. "
                    f"This document may represent illegally aggregated personal data "
                    f"or a security breach artifact. Immediate security review required."
                )
        return None

    def _build_breakdown(self, findings: List[NLPFinding]) -> Dict:
        """Organizes findings by category for the dashboard's breakdown chart."""
        breakdown = {}
        for f in findings:
            cat = f.category
            if cat not in breakdown:
                breakdown[cat] = {
                    "highest_score": 0.0,
                    "total_count": 0,
                    "entity_types": []
                }
            breakdown[cat]["highest_score"] = round(
                max(breakdown[cat]["highest_score"], f.final_score), 1
            )
            breakdown[cat]["total_count"] += f.count
            if f.entity_type not in breakdown[cat]["entity_types"]:
                breakdown[cat]["entity_types"].append(f.entity_type)
        return breakdown

    def _build_report(
        self,
        score: float,
        top_findings: List[NLPFinding],
        breakdown: Dict,
        breach_alert: Optional[str]
    ) -> RiskReport:

        if score >= 75:
            level, color = "HIGH", "#d50000"
            summary = (
                "This document contains highly sensitive information. "
                "Strict access controls, encryption, and compliance review are required "
                "before this document is stored, shared, or processed."
            )
            recommendations = [
                "Encrypt this document immediately using AES-256 encryption",
                "Restrict access to authorized personnel only — apply Role-Based Access Control",
                "Enable full audit logging for every access to this document",
                "Review for GDPR / HIPAA / local data protection law compliance",
                "Consider redacting sensitive identifiers before any distribution",
                "Do not transmit via email — use a secure file transfer protocol"
            ]
        elif score >= 40:
            level, color = "MEDIUM", "#e65100"
            summary = (
                "This document contains moderately sensitive data. "
                "Controlled access and basic protection measures are recommended."
            )
            recommendations = [
                "Apply password protection before sharing externally",
                "Avoid sending through unsecured email channels",
                "Maintain an access log for this document",
                "Review whether all sensitive fields are necessary for the document's purpose",
                "Inform relevant data owners that their information is present"
            ]
        else:
            level, color = "LOW", "#2e7d32"
            summary = (
                "Minimal sensitive content detected. "
                "Standard document handling procedures are sufficient."
            )
            recommendations = [
                "Apply standard organizational document handling procedures",
                "Periodic review recommended as document content may change over time"
            ]

        return RiskReport(
            total_score=score,
            sensitivity_level=level,
            color_code=color,
            summary=summary,
            recommendations=recommendations,
            breakdown=breakdown,
            top_findings=top_findings,
            data_breach_alert=breach_alert,
            total_findings_count=sum(f.count for f in top_findings)
        )