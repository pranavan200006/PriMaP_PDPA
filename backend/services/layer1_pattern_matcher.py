"""
Layer 1 — Comprehensive Pattern Matcher
60+ entity types across 12 categories covering every common real-world document type.
All regex pre-compiled at startup. Zero per-request compilation cost.
"""

import re
import json
import logging
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

logger = logging.getLogger(__name__)


@dataclass
class PatternFinding:
    entity_type: str
    category: str
    matched_text: str
    base_score: int
    position: int
    count: int = 1


# ═══════════════════════════════════════════════════════════════════════════════
# REGEX PATTERNS
# ═══════════════════════════════════════════════════════════════════════════════
REGEX_PATTERNS: List[Dict] = [

    # ── SECURITY / CREDENTIALS ────────────────────────────────────────────────
    {"name": "Private Key Block",
     "category": "security", "base_score": 99,
     "regex": r'-----BEGIN\s+(?:RSA\s+|EC\s+|DSA\s+|OPENSSH\s+)?PRIVATE\s+KEY-----'},

    {"name": "Password in Plaintext",
     "category": "security", "base_score": 96,
     "regex": r'\b(?:password|passwd|pwd|pass)\s*[:=]\s*\S{4,64}\b'},

    {"name": "AWS Access Key ID",
     "category": "security", "base_score": 96,
     "regex": r'\b(?:AKIA|ASIA|AROA|AIDA|ANPA|ANVA)[A-Z0-9]{16}\b'},

    {"name": "API Key / Secret Token",
     "category": "security", "base_score": 93,
     "regex": r'\b(?:api[_\-]?key|api[_\-]?secret|access[_\-]?token|auth[_\-]?token|bearer[_\-]?token|client[_\-]?secret)\s*[:=]\s*[A-Za-z0-9_\-\.\/+]{20,}'},

    {"name": "Database Connection String",
     "category": "security", "base_score": 92,
     "regex": r'(?:mongodb|postgresql|postgres|mysql|mssql|redis|amqp|rabbit|jdbc|sqlite)[+a-z]*://[^\s"\'<>]{10,}'},

    {"name": "URL with Embedded Credentials",
     "category": "security", "base_score": 91,
     "regex": r'https?://[a-zA-Z0-9._%-]+:[a-zA-Z0-9._%-!@#$%^&*]{3,}@[a-zA-Z0-9.\-]+'},

    {"name": "JWT Token",
     "category": "security", "base_score": 88,
     "regex": r'\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b'},

    {"name": "SSH Public Key",
     "category": "security", "base_score": 82,
     "regex": r'\bssh-(?:rsa|ed25519|ecdsa)\s+[A-Za-z0-9+/]{40,}'},

    # ── IDENTITY DOCUMENTS ────────────────────────────────────────────────────
    {"name": "Social Security Number (US)",
     "category": "identity", "base_score": 97,
     "regex": r'\b(?!000|666|9\d{2})\d{3}[- ](?!00)\d{2}[- ](?!0000)\d{4}\b'},

    {"name": "National ID / NIC (Sri Lanka)",
     "category": "identity", "base_score": 93,
     "regex": r'\b(?:[0-9]{9}[VXvx]|[0-9]{12})\b'},

    {"name": "Passport Number",
     "category": "identity", "base_score": 92,
     "regex": r'\b(?:Passport\s*(?:No\.?|Number|#)\s*[:\-]?\s*)?[A-Z]{1,2}[0-9]{6,9}\b'},

    {"name": "Aadhaar Number (India)",
     "category": "identity", "base_score": 93,
     "regex": r'\b[2-9]{1}[0-9]{3}\s?[0-9]{4}\s?[0-9]{4}\b'},

    {"name": "PAN Card (India)",
     "category": "identity", "base_score": 88,
     "regex": r'\b[A-Z]{5}[0-9]{4}[A-Z]\b'},

    {"name": "Driver License",
     "category": "identity", "base_score": 82,
     "regex": r'\b(?:DL|D/L|Driver[\'s]?\s+Lic(?:ence|ense)?)\s*[#:No.]*\s*[A-Z0-9\-]{6,15}\b'},

    {"name": "Biometric Reference",
     "category": "identity", "base_score": 90,
     "regex": r'\b(?:fingerprint|retina\s+scan|iris\s+scan|biometric\s+(?:id|data|hash)|facial\s+recognition)\b'},

    {"name": "Date of Birth",
     "category": "identity", "base_score": 72,
     "regex": r'\b(?:DOB|D\.O\.B\.?|Date\s+of\s+Birth|Born\s+on|Birth\s+Date)\s*[:\-]?\s*\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}\b'},

    {"name": "Age",
     "category": "identity", "base_score": 42,
     "regex": r'\b(?:Age|Aged)\s*[:\-]?\s*\d{1,3}\s*(?:years?|yrs?|y\.o\.?)?\b'},

    {"name": "Gender / Sex",
     "category": "identity", "base_score": 38,
     "regex": r'\b(?:Gender|Sex)\s*[:\-]\s*(?:Male|Female|Non-Binary|Transgender|M|F|NB)\b'},

    # ── FINANCIAL ─────────────────────────────────────────────────────────────
    {"name": "Credit / Debit Card Number",
     "category": "financial", "base_score": 97,
     "regex": r'\b(?:4[0-9]{12}(?:[0-9]{3,6})?|5[1-5][0-9]{14}|2[2-7]\d{14}|3[47][0-9]{13}|3(?:0[0-5]|[68]\d)\d{11}|6(?:011|5\d{2})\d{12}|(?:2131|1800|35\d{3})\d{11})\b'},

    {"name": "Card CVV / CVC",
     "category": "financial", "base_score": 94,
     "regex": r'\b(?:CVV|CVC|CVV2|CVC2|security\s+code)\s*[:\-]?\s*\d{3,4}\b'},

    {"name": "IBAN",
     "category": "financial", "base_score": 93,
     "regex": r'\b[A-Z]{2}[0-9]{2}[A-Z0-9]{4}[0-9]{7}(?:[A-Z0-9]{0,16})?\b'},

    {"name": "Bank Account Number",
     "category": "financial", "base_score": 91,
     "regex": r'\b(?:A/C|Acc(?:ount)?(?:\s+No\.?|\s+Number|\s+#))\s*[:\-]?\s*\d{6,18}\b'},

    {"name": "SWIFT / BIC Code",
     "category": "financial", "base_score": 76,
     "regex": r'\b[A-Z]{4}[A-Z]{2}[A-Z0-9]{2}(?:[A-Z0-9]{3})?\b'},

    {"name": "Tax Identification Number",
     "category": "financial", "base_score": 84,
     "regex": r'\b(?:TIN|Tax\s*ID|Tax\s*No\.?|EIN|VAT\s*(?:No\.?|Reg\.?)|GST\s*No\.?)\s*[:\-#]?\s*[A-Z0-9\-]{6,20}\b'},

    {"name": "Routing Number (ABA)",
     "category": "financial", "base_score": 85,
     "regex": r'\b(?:routing\s+(?:no|number|#)|ABA\s+no)\s*[:\-]?\s*[0-9]{9}\b'},

    {"name": "Salary / Compensation Figure",
     "category": "financial", "base_score": 74,
     "regex": r'\b(?:salary|gross\s+pay|net\s+pay|annual\s+(?:salary|income|compensation)|CTC|remuneration)\s*[:\-]?\s*(?:Rs\.?|USD?|LKR|GBP|EUR|£|\$|€)?\s*[\d,]{4,}(?:\.\d{2})?\b'},

    {"name": "Monetary Amount",
     "category": "financial", "base_score": 42,
     "regex": r'(?:Rs\.?\s*|USD?\s*|LKR\s*|GBP\s*|EUR\s*|£|€|\$)\s*[\d,]{4,}(?:\.\d{2})?'},

    # ── HEALTH / MEDICAL ──────────────────────────────────────────────────────
    {"name": "Medical Record Number",
     "category": "health", "base_score": 90,
     "regex": r'\b(?:MRN|Medical\s+Record\s+(?:No\.?|Number|#)|Patient\s+(?:ID|No\.?))\s*[:\-#]?\s*[A-Z0-9\-]{4,15}\b'},

    {"name": "ICD-10 Diagnosis Code",
     "category": "health", "base_score": 84,
     "regex": r'\b[A-TV-Z][0-9]{2}(?:\.[0-9A-Z]{1,4})?\b'},

    {"name": "NHS / NHI Number",
     "category": "health", "base_score": 88,
     "regex": r'\b(?:NHS|NHI)\s*(?:No\.?|Number|#|:)\s*[0-9\s\-]{8,12}\b'},

    {"name": "Blood Type",
     "category": "health", "base_score": 62,
     "regex": r'\b(?:Blood\s+(?:Type|Group))\s*[:\-]?\s*(?:A|B|AB|O)[+\-]\b'},

    {"name": "Drug / Prescription Dosage",
     "category": "health", "base_score": 68,
     "regex": r'\b\d+\s*(?:mg|mcg|ml|units?|IU)\s+(?:of\s+)?[A-Za-z]{3,30}\b'},

    {"name": "Health Insurance Policy Number",
     "category": "health", "base_score": 85,
     "regex": r'\b(?:Insurance\s+(?:ID|No\.?)|Policy\s+(?:No\.?|#|Number))\s*[:\-]?\s*[A-Z0-9\-]{5,20}\b'},

    # ── CONTACT / PERSONAL ────────────────────────────────────────────────────
    {"name": "Email Address",
     "category": "personal", "base_score": 58,
     "regex": r'\b[a-zA-Z0-9._%+\-]{1,64}@[a-zA-Z0-9.\-]{1,253}\.[a-zA-Z]{2,}\b'},

    {"name": "Phone Number",
     "category": "personal", "base_score": 57,
     "regex": r'(?:\+\d{1,3}[\s\-.]?)?\(?\d{2,4}\)?[\s\-.]?\d{3,4}[\s\-.]?\d{3,6}(?:\s*(?:ext|x|#)\s*\d{1,5})?'},

    {"name": "Physical Address",
     "category": "personal", "base_score": 62,
     "regex": r'\b\d{1,5}[,\s]+[A-Za-z0-9\s,\.]{5,60}(?:Street|St\b|Road|Rd\b|Lane|Ln\b|Avenue|Ave\b|Drive|Dr\b|Boulevard|Blvd|Way\b|Place|Pl\b|Close|Court|Ct\b|Crescent|Cres\b|Terrace|Grove)\b'},

    {"name": "Postal / ZIP Code",
     "category": "personal", "base_score": 32,
     "regex": r'\b(?:[A-Z]{1,2}\d[A-Z\d]?\s?\d[A-Z]{2}|\d{5}(?:-\d{4})?|[0-9]{4,6})\b'},

    {"name": "LinkedIn Profile URL",
     "category": "personal", "base_score": 32,
     "regex": r'linkedin\.com/in/[a-zA-Z0-9\-_%]+'},

    # ── TECHNICAL / NETWORK ───────────────────────────────────────────────────
    {"name": "IPv4 Address",
     "category": "technical", "base_score": 46,
     "regex": r'\b(?:(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\.){3}(?:25[0-5]|2[0-4]\d|[01]?\d\d?)\b'},

    {"name": "IPv6 Address",
     "category": "technical", "base_score": 48,
     "regex": r'\b(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}\b'},

    {"name": "MAC Address",
     "category": "technical", "base_score": 52,
     "regex": r'\b(?:[0-9A-Fa-f]{2}[:\-]){5}[0-9A-Fa-f]{2}\b'},

    {"name": "Internal Network Hostname",
     "category": "technical", "base_score": 44,
     "regex": r'\b(?:srv|server|host|node|db|prod|dev|stg)-[a-z0-9\-]{2,20}\.(?:local|internal|corp|lan|intranet)\b'},

    # ── LEGAL / COMPLIANCE ────────────────────────────────────────────────────
    {"name": "Case / Court Reference",
     "category": "legal", "base_score": 70,
     "regex": r'\b(?:Case\s+(?:No\.?|Number|#)|Docket\s+(?:No\.?|#)|Court\s+Ref\.?)\s*[:\-]?\s*[A-Z0-9\/\-]{4,20}\b'},

    {"name": "Contract / Agreement Number",
     "category": "legal", "base_score": 64,
     "regex": r'\b(?:Contract|Agreement|Order|PO|SO)\s+(?:No\.?|Number|#)\s*[:\-]?\s*[A-Z0-9\-]{4,20}\b'},

    # ── VEHICLE / PROPERTY ────────────────────────────────────────────────────
    {"name": "Vehicle Registration Plate",
     "category": "personal", "base_score": 48,
     "regex": r'\b[A-Z]{2,3}[\s\-]?\d{4}\b'},

    {"name": "VIN (Vehicle ID Number)",
     "category": "personal", "base_score": 58,
     "regex": r'\b[A-HJ-NPR-Z0-9]{17}\b'},

    # ── CORPORATE ─────────────────────────────────────────────────────────────
    {"name": "Company Registration Number",
     "category": "corporate", "base_score": 55,
     "regex": r'\b(?:Reg(?:istration)?\s*(?:No\.?|#|Number)|Company\s*No\.?|CRN)\s*[:\-]?\s*[A-Z0-9\-\/]{4,15}\b'},

    {"name": "Employee ID",
     "category": "corporate", "base_score": 52,
     "regex": r'\b(?:Employee\s+(?:ID|No\.?|#)|Staff\s+(?:ID|No\.?)|EMP\s*[:\-]?\s*[A-Z0-9\-]{3,12})\b'},
]


# ═══════════════════════════════════════════════════════════════════════════════
# KEYWORD GROUPS
# ═══════════════════════════════════════════════════════════════════════════════
KEYWORD_GROUPS: List[Dict] = [
    # Classification
    {"word": "top secret",               "category": "classification", "base_score": 92},
    {"word": "strictly confidential",    "category": "classification", "base_score": 90},
    {"word": "confidential",             "category": "classification", "base_score": 72},
    {"word": "restricted",               "category": "classification", "base_score": 67},
    {"word": "for official use only",    "category": "classification", "base_score": 62},
    {"word": "internal use only",        "category": "classification", "base_score": 58},
    {"word": "not for distribution",     "category": "classification", "base_score": 58},
    {"word": "do not disclose",          "category": "classification", "base_score": 60},
    {"word": "privileged communication", "category": "classification", "base_score": 72},
    {"word": "attorney-client privilege","category": "classification", "base_score": 80},
    {"word": "trade secret",             "category": "classification", "base_score": 86},
    {"word": "classified",               "category": "classification", "base_score": 70},
    {"word": "proprietary information",  "category": "classification", "base_score": 52},

    # Health
    {"word": "hiv positive",             "category": "health", "base_score": 92},
    {"word": "hiv status",               "category": "health", "base_score": 90},
    {"word": "hiv",                      "category": "health", "base_score": 82},
    {"word": "cancer diagnosis",         "category": "health", "base_score": 88},
    {"word": "malignant",                "category": "health", "base_score": 84},
    {"word": "terminal illness",         "category": "health", "base_score": 88},
    {"word": "psychiatric disorder",     "category": "health", "base_score": 86},
    {"word": "mental health condition",  "category": "health", "base_score": 84},
    {"word": "depression",               "category": "health", "base_score": 72},
    {"word": "schizophrenia",            "category": "health", "base_score": 84},
    {"word": "substance abuse",          "category": "health", "base_score": 82},
    {"word": "drug addiction",           "category": "health", "base_score": 84},
    {"word": "medical history",          "category": "health", "base_score": 80},
    {"word": "patient record",           "category": "health", "base_score": 84},
    {"word": "clinical notes",           "category": "health", "base_score": 80},
    {"word": "disability",               "category": "health", "base_score": 72},
    {"word": "genetic data",             "category": "health", "base_score": 88},
    {"word": "dna profile",              "category": "health", "base_score": 90},
    {"word": "biometric data",           "category": "health", "base_score": 88},
    {"word": "vaccination record",       "category": "health", "base_score": 68},
    {"word": "medical certificate",      "category": "health", "base_score": 74},
    {"word": "hospital admission",       "category": "health", "base_score": 76},
    {"word": "treatment plan",           "category": "health", "base_score": 72},
    {"word": "chronic condition",        "category": "health", "base_score": 70},

    # Financial
    {"word": "bank account details",     "category": "financial", "base_score": 88},
    {"word": "credit card details",      "category": "financial", "base_score": 92},
    {"word": "net worth",                "category": "financial", "base_score": 74},
    {"word": "credit score",             "category": "financial", "base_score": 82},
    {"word": "credit rating",            "category": "financial", "base_score": 80},
    {"word": "tax return",               "category": "financial", "base_score": 78},
    {"word": "bank statement",           "category": "financial", "base_score": 82},
    {"word": "payroll",                  "category": "financial", "base_score": 68},
    {"word": "salary",                   "category": "financial", "base_score": 62},
    {"word": "mortgage",                 "category": "financial", "base_score": 68},
    {"word": "loan agreement",           "category": "financial", "base_score": 72},
    {"word": "bankruptcy",               "category": "financial", "base_score": 80},
    {"word": "insolvency",               "category": "financial", "base_score": 80},
    {"word": "investment portfolio",     "category": "financial", "base_score": 74},
    {"word": "insider trading",          "category": "financial", "base_score": 92},
    {"word": "insider information",      "category": "financial", "base_score": 93},
    {"word": "material non-public",      "category": "financial", "base_score": 90},
    {"word": "audit findings",           "category": "financial", "base_score": 68},

    # Legal
    {"word": "criminal record",          "category": "legal", "base_score": 90},
    {"word": "prior conviction",         "category": "legal", "base_score": 90},
    {"word": "arrested",                 "category": "legal", "base_score": 82},
    {"word": "indictment",               "category": "legal", "base_score": 84},
    {"word": "subpoena",                 "category": "legal", "base_score": 84},
    {"word": "search warrant",           "category": "legal", "base_score": 82},
    {"word": "legal hold",               "category": "legal", "base_score": 78},
    {"word": "litigation",               "category": "legal", "base_score": 68},
    {"word": "settlement agreement",     "category": "legal", "base_score": 74},
    {"word": "non-disclosure agreement", "category": "legal", "base_score": 66},
    {"word": "power of attorney",        "category": "legal", "base_score": 72},
    {"word": "without prejudice",        "category": "legal", "base_score": 70},
    {"word": "whistleblower",            "category": "legal", "base_score": 78},
    {"word": "regulatory investigation", "category": "legal", "base_score": 80},

    # Personal / protected characteristics
    {"word": "sexual orientation",       "category": "personal", "base_score": 76},
    {"word": "gender identity",          "category": "personal", "base_score": 74},
    {"word": "religion",                 "category": "personal", "base_score": 58},
    {"word": "religious beliefs",        "category": "personal", "base_score": 62},
    {"word": "political opinion",        "category": "personal", "base_score": 68},
    {"word": "ethnicity",                "category": "personal", "base_score": 62},
    {"word": "racial origin",            "category": "personal", "base_score": 66},
    {"word": "marital status",           "category": "personal", "base_score": 46},
    {"word": "pregnancy",                "category": "personal", "base_score": 66},
    {"word": "trade union membership",   "category": "personal", "base_score": 58},
    {"word": "next of kin",              "category": "personal", "base_score": 52},
    {"word": "emergency contact",        "category": "personal", "base_score": 50},

    # Security
    {"word": "encryption key",           "category": "security", "base_score": 92},
    {"word": "private key",              "category": "security", "base_score": 94},
    {"word": "root password",            "category": "security", "base_score": 96},
    {"word": "admin credentials",        "category": "security", "base_score": 92},
    {"word": "zero day",                 "category": "security", "base_score": 80},
    {"word": "exploit",                  "category": "security", "base_score": 72},
    {"word": "penetration test results", "category": "security", "base_score": 78},
    {"word": "security breach",          "category": "security", "base_score": 86},
    {"word": "data breach",              "category": "security", "base_score": 90},
    {"word": "ransomware",               "category": "security", "base_score": 84},

    # Corporate
    {"word": "merger and acquisition",   "category": "corporate", "base_score": 78},
    {"word": "acquisition target",       "category": "corporate", "base_score": 80},
    {"word": "board resolution",         "category": "corporate", "base_score": 72},
    {"word": "board minutes",            "category": "corporate", "base_score": 72},
    {"word": "strategic plan",           "category": "corporate", "base_score": 64},
    {"word": "competitive intelligence", "category": "corporate", "base_score": 72},
    {"word": "earnings forecast",        "category": "corporate", "base_score": 74},
    {"word": "retrenchment",             "category": "corporate", "base_score": 68},
    {"word": "redundancy plan",          "category": "corporate", "base_score": 70},
    {"word": "hostile takeover",         "category": "corporate", "base_score": 82},
    {"word": "insider information",      "category": "corporate", "base_score": 93},
    {"word": "price fixing",             "category": "corporate", "base_score": 86},
]


class Layer1PatternMatcher:

    def __init__(self, keywords_path: Optional[str] = None):
        self.regex_patterns = list(REGEX_PATTERNS)
        self.keyword_groups = list(KEYWORD_GROUPS)

        if keywords_path:
            try:
                with open(keywords_path) as f:
                    extra = json.load(f)
                self.regex_patterns.extend(extra.get("patterns", []))
                self.keyword_groups.extend(extra.get("keywords", []))
                logger.info(f"Merged {len(extra.get('patterns', []))} extra patterns.")
            except FileNotFoundError:
                logger.info("No external keyword file — using built-in patterns only.")
            except Exception as e:
                logger.warning(f"Could not load keyword file: {e}")

        self._compiled: List[Tuple[re.Pattern, Dict]] = []
        for p in self.regex_patterns:
            try:
                self._compiled.append(
                    (re.compile(p["regex"], re.IGNORECASE | re.MULTILINE), p)
                )
            except re.error as e:
                logger.warning(f"Invalid regex '{p['name']}': {e}")

        logger.info(f"Layer 1 ready: {len(self._compiled)} regex + {len(self.keyword_groups)} keyword patterns.")

    def analyze(self, text: str) -> List[PatternFinding]:
        findings: List[PatternFinding] = []
        findings.extend(self._run_regex(text))
        findings.extend(self._run_keywords(text))
        return self._deduplicate(findings)

    def _run_regex(self, text: str) -> List[PatternFinding]:
        results = []
        for pattern, cfg in self._compiled:
            matches = list(pattern.finditer(text))
            if not matches:
                continue
            first = matches[0]
            results.append(PatternFinding(
                entity_type=cfg["name"],
                category=cfg["category"],
                matched_text=self._mask(first.group()),
                base_score=cfg["base_score"],
                position=first.start(),
                count=len(matches),
            ))
        return results

    def _run_keywords(self, text: str) -> List[PatternFinding]:
        results = []
        text_lower = text.lower()
        for kw in self.keyword_groups:
            word = kw["word"].lower()
            wlen = len(word)
            count, first_pos, start = 0, -1, 0
            while True:
                pos = text_lower.find(word, start)
                if pos == -1:
                    break
                before_ok = pos == 0 or not text_lower[pos - 1].isalpha()
                after_ok = (pos + wlen) >= len(text_lower) or not text_lower[pos + wlen].isalpha()
                if before_ok and after_ok:
                    count += 1
                    if first_pos < 0:
                        first_pos = pos
                start = pos + 1
            if count > 0:
                results.append(PatternFinding(
                    entity_type=kw["word"].title(),
                    category=kw["category"],
                    matched_text=kw["word"],
                    base_score=kw["base_score"],
                    position=first_pos,
                    count=count,
                ))
        return results

    def _mask(self, text: str) -> str:
        n = len(text)
        if n <= 4: return "****"
        if n <= 8: return text[:2] + "*" * (n - 4) + text[-2:]
        return text[:4] + "*" * (n - 8) + text[-4:]

    def _deduplicate(self, findings: List[PatternFinding]) -> List[PatternFinding]:
        merged: Dict[str, PatternFinding] = {}
        for f in findings:
            if f.entity_type in merged:
                merged[f.entity_type].count += f.count
            else:
                merged[f.entity_type] = f
        return list(merged.values())