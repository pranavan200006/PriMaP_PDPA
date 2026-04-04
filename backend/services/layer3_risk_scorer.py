"""
Layer 3 — Calibrated Risk Scorer

Scoring design:
  1. Highest-severity finding anchors the score
  2. Sub-linear frequency scaling (100 phone numbers ≠ 100x dangerous)
  3. Category diversity bonus (multi-category PII = complete profile)
  4. PII combination bonus (identity + health = far more dangerous than either alone)
  5. Document-type modifier (CVs expected to have PII; data dumps are not)
  6. Score is fully explainable — every component is logged
"""

import math
import logging
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple
from .layer2_nlp_analyzer import NLPFinding

logger = logging.getLogger(__name__)


@dataclass
class RiskReport:
    total_score: float
    sensitivity_level: str          # LOW | MEDIUM | HIGH
    color_code: str
    summary: str
    recommendations: List[str]
    breakdown: Dict
    top_findings: List[NLPFinding]
    data_breach_alert: Optional[str]
    total_findings_count: int
    score_explanation: str
    detected_document_type: str


# ── Category weights ──────────────────────────────────────────────────────────
# Ordered by real-world data protection severity (GDPR Art.9, PDPA, HIPAA).
_CATEGORY_WEIGHTS: Dict[str, float] = {
    "security":       1.00,   # credentials, keys — immediate operational risk
    "financial":      0.97,   # bank, credit card, salary
    "health":         0.95,   # special category under GDPR/PDPA
    "identity":       0.92,   # passport, NIC, SSN, biometric
    "legal":          0.85,   # criminal records, proceedings
    "combination":    0.82,   # PII combo synthetic findings
    "classification": 0.80,   # doc labels (confidential, top secret)
    "personal":       0.65,   # email, phone, address
    "technical":      0.45,   # IPs, MACs
    "corporate":      0.35,   # org names, strategy docs
}

# ── Document-type baseline modifiers ─────────────────────────────────────────
# (pattern_in_filename, multiplier, reason)
# Checked in order — first match wins.
_DOC_TYPE_MODIFIERS: List[Tuple[str, float, str]] = [
    ("data_dump",     1.35, "data dump"),
    ("database",      1.28, "database export"),
    ("dump",          1.28, "data dump artifact"),
    ("export",        1.18, "data export"),
    ("bulk",          1.20, "bulk data file"),
    ("register",      1.18, "data register"),
    ("catalog",       1.15, "data catalog"),
    ("payroll",       1.12, "payroll document"),
    ("medical",       1.12, "medical document"),
    ("clinical",      1.12, "clinical document"),
    ("patient",       1.12, "patient document"),
    ("hr",            1.08, "HR document"),
    ("personnel",     1.08, "personnel file"),
    ("contract",      0.98, "contract document"),
    ("agreement",     0.95, "agreement document"),
    ("invoice",       0.92, "invoice"),
    ("report",        0.90, "general report"),
    ("policy",        0.85, "policy document"),
    ("procedure",     0.85, "procedure document"),
    ("cv",            0.78, "CV / resume"),
    ("resume",        0.78, "CV / resume"),
    ("curriculum",    0.78, "CV / resume"),
    ("profile",       0.82, "personal profile"),
    ("draft",         0.88, "draft document"),
    ("template",      0.68, "template file"),
    ("sample",        0.62, "sample file"),
    ("test",          0.58, "test file"),
    ("example",       0.58, "example file"),
    ("demo",          0.58, "demo file"),
]

# ── Document-type content detection ──────────────────────────────────────────
_CONTENT_SIGNALS: Dict[str, List[str]] = {
    "cv":          ["curriculum vitae", "work experience", "education", "skills", "references", "career objective", "internship"],
    "medical":     ["patient name", "diagnosis", "prescription", "clinical", "medical history", "treatment", "dosage"],
    "financial":   ["bank statement", "transaction", "balance", "debit", "credit", "account no", "ledger"],
    "legal":       ["hereby", "whereas", "indemnify", "breach", "jurisdiction", "plaintiff", "defendant", "hereinafter"],
    "hr":          ["employee", "payroll", "leave", "appraisal", "performance review", "resignation", "onboarding"],
    "register":    ["data register", "pii register", "data catalog", "retention period", "data category", "data subject"],
    "security":    ["vulnerability", "penetration", "cve-", "exploit", "patch", "firewall", "threat intelligence"],
    "contract":    ["agreement", "parties agree", "terms and conditions", "governing law", "signed by", "consideration"],
    "financial_report": ["revenue", "ebitda", "profit and loss", "balance sheet", "cash flow", "earnings per share"],
}

# ── Thresholds ────────────────────────────────────────────────────────────────
_CONTEXT_THRESHOLD = 0.28     # BART below this → ignore finding
_BREACH_THRESHOLD  = 10       # occurrences of HIGH-risk entity → breach alert
_HIGH_BASE_SCORE   = 75       # entities above this get escalating frequency scaling
_TOP_N_FINDINGS    = 7        # findings surfaced in API response


class Layer3RiskScorer:

    def calculate(
        self,
        nlp_findings: List[NLPFinding],
        filename: str = "",
        document_type: str = "unknown",
    ) -> RiskReport:

        if not nlp_findings:
            return self._empty_report(document_type)

        # 1 — Filter noise
        meaningful = [f for f in nlp_findings if f.context_score >= _CONTEXT_THRESHOLD]
        if not meaningful:
            return self._empty_report(document_type)

        # 2 — Score each finding
        for f in meaningful:
            f.final_score = self._score_finding(f)

        # 3 — Sort by final score descending
        meaningful.sort(key=lambda f: f.final_score, reverse=True)

        # 4 — Aggregate: anchor + diminishing additional + diversity bonus
        anchor    = meaningful[0].final_score
        addl      = sum(f.final_score * (1 / (i + 2)) for i, f in enumerate(meaningful[1:]))
        cats      = {f.category for f in meaningful}
        diversity = (len(cats) - 1) * 4.5

        raw = anchor + (addl * 0.38) + diversity

        # 5 — Document-type modifier
        modifier, mod_reason, detected_type = self._get_modifier(filename, document_type)
        adjusted = round(min(100.0, max(0.0, raw * modifier)), 1)

        # 6 — Breach check
        breach = self._check_breach(meaningful)

        # 7 — Breakdown by category
        breakdown = self._build_breakdown(meaningful)

        # 8 — Score explanation
        explanation = (
            f"Anchor: {round(anchor,1)} | "
            f"Additional: +{round(addl*0.38,1)} | "
            f"Diversity bonus ({len(cats)} cats): +{round(diversity,1)} | "
            f"Raw: {round(raw,1)} | "
            f"Doc modifier ×{modifier} ({mod_reason}) | "
            f"Final: {adjusted}"
        )

        return self._build_report(
            score=adjusted,
            top_findings=meaningful[:_TOP_N_FINDINGS],
            breakdown=breakdown,
            breach=breach,
            explanation=explanation,
            doc_type=detected_type,
        )

    # ── Scoring ───────────────────────────────────────────────────────────────

    def _score_finding(self, f: NLPFinding) -> float:
        weight = _CATEGORY_WEIGHTS.get(f.category, 0.5)
        freq   = self._freq_mult(f.base_score, f.count)
        return f.base_score * f.context_score * weight * freq

    def _freq_mult(self, base_score: int, count: int) -> float:
        """
        High-risk items (passports, credit cards): escalating returns.
        Medium-risk (salary, health terms): square-root growth.
        Low-risk (org names, dates): logarithmic diminishing returns.
        """
        if count <= 1:
            return 1.0
        if base_score >= _HIGH_BASE_SCORE:
            m = 1.0 + (0.15 * math.log1p(count - 1)) + (0.004 * (count - 1))
            return min(3.2, m)
        elif base_score >= 45:
            m = 1.0 + (0.10 * math.sqrt(count - 1))
            return min(2.4, m)
        else:
            m = 1.0 + (0.07 * math.log1p(count - 1))
            return min(1.5, m)

    # ── Document type ─────────────────────────────────────────────────────────

    def _get_modifier(
        self, filename: str, detected_type: str
    ) -> Tuple[float, str, str]:
        lower = filename.lower()

        # Filename match takes highest priority
        for pattern, mult, reason in _DOC_TYPE_MODIFIERS:
            if pattern in lower:
                return mult, reason, detected_type or pattern

        # Detected type from content signals
        if detected_type and detected_type != "unknown":
            for pattern, mult, reason in _DOC_TYPE_MODIFIERS:
                if pattern in detected_type:
                    return mult, reason, detected_type

        return 1.0, "standard document", detected_type or "unknown"

    # ── Breach detection ──────────────────────────────────────────────────────

    def _check_breach(self, findings: List[NLPFinding]) -> Optional[str]:
        for f in findings:
            if f.base_score >= _HIGH_BASE_SCORE and f.count > _BREACH_THRESHOLD:
                return (
                    f"POTENTIAL DATA BREACH ARTIFACT: '{f.entity_type}' appears "
                    f"{f.count} times. No legitimate personal document contains this "
                    f"many high-risk identifiers. This may represent illegally "
                    f"aggregated personal data. Immediate security review required."
                )
        return None

    # ── Breakdown ─────────────────────────────────────────────────────────────

    def _build_breakdown(self, findings: List[NLPFinding]) -> Dict:
        bd: Dict = {}
        for f in findings:
            cat = f.category
            if cat not in bd:
                bd[cat] = {"highest_score": 0.0, "total_count": 0, "entity_types": []}
            bd[cat]["highest_score"] = round(
                max(bd[cat]["highest_score"], f.final_score), 1
            )
            bd[cat]["total_count"] += f.count
            if f.entity_type not in bd[cat]["entity_types"]:
                bd[cat]["entity_types"].append(f.entity_type)
        return bd

    # ── Report builders ───────────────────────────────────────────────────────

    def _empty_report(self, doc_type: str) -> "RiskReport":
        return self._build_report(2.0, [], {}, None, "No significant findings.", doc_type)

    def _build_report(
        self,
        score: float,
        top_findings: List[NLPFinding],
        breakdown: Dict,
        breach: Optional[str],
        explanation: str,
        doc_type: str,
    ) -> "RiskReport":

        if score >= 80:
            level, color = "HIGH", "#d50000"
            summary = (
                "This document contains highly sensitive information. "
                "Strict access controls, encryption, and compliance review are "
                "required before storing, sharing, or processing this document."
            )
            recs = [
                "Encrypt immediately using AES-256 encryption",
                "Apply Role-Based Access Control (RBAC) — restrict to authorised personnel only",
                "Enable full audit logging for every access to this document",
                "Review for GDPR / HIPAA / PDPA / local data protection law compliance",
                "Redact sensitive identifiers before any external distribution",
                "Do not transmit via email — use a secure, encrypted file transfer protocol",
                "Consider data minimisation: retain only what is strictly necessary",
                "Notify your Data Protection Officer (DPO) if this is an unexpected finding",
            ]
        elif score >= 45:
            level, color = "MEDIUM", "#e65100"
            summary = (
                "This document contains moderately sensitive data. "
                "Controlled access and standard data protection measures are recommended."
            )
            recs = [
                "Apply password protection before sharing externally",
                "Avoid sending via unsecured email channels",
                "Maintain an access log for this document",
                "Review whether all sensitive fields are necessary for the document's purpose",
                "Inform data owners that their information is present in this document",
            ]
        else:
            level, color = "LOW", "#2e7d32"
            summary = (
                "Minimal sensitive content detected. "
                "Standard document handling procedures are sufficient."
            )
            recs = [
                "Apply standard organisational document handling procedures",
                "Periodic content review recommended as document content may evolve",
            ]

        return RiskReport(
            total_score=score,
            sensitivity_level=level,
            color_code=color,
            summary=summary,
            recommendations=recs,
            breakdown=breakdown,
            top_findings=top_findings,
            data_breach_alert=breach,
            total_findings_count=sum(f.count for f in top_findings),
            score_explanation=explanation,
            detected_document_type=doc_type,
        )