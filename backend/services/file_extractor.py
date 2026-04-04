"""
File Extractor — extracts clean text + metadata from PDF, DOCX, XLSX, TXT, CSV.
Also infers document type from both filename and content.
"""

import os
import re
import logging
from typing import Tuple, Dict, List, Optional

logger = logging.getLogger(__name__)

# Content signals per document type — more signals = more confident match
_DOC_TYPE_SIGNALS: Dict[str, List[str]] = {
    "cv":           ["curriculum vitae", "work experience", "education background",
                     "skills", "references", "career objective", "internship",
                     "academic qualifications", "professional summary"],
    "medical":      ["patient name", "diagnosis", "prescription", "clinical notes",
                     "medical history", "treatment plan", "dosage", "consultant",
                     "hospital", "discharge summary", "radiology"],
    "financial":    ["bank statement", "transaction", "debit", "credit", "account no",
                     "balance", "ledger", "cash flow", "profit and loss", "balance sheet"],
    "legal":        ["hereby agrees", "whereas", "indemnify", "jurisdiction",
                     "plaintiff", "defendant", "hereinafter referred", "without prejudice",
                     "governing law", "binding agreement"],
    "hr":           ["employee", "payroll", "annual leave", "appraisal",
                     "performance review", "resignation", "onboarding", "staff id",
                     "employment contract", "disciplinary"],
    "register":     ["data register", "pii register", "data catalog", "data subject",
                     "retention period", "data category", "processing purpose",
                     "lawful basis", "data controller"],
    "security":     ["vulnerability", "penetration test", "cve-", "exploit",
                     "patch", "firewall", "threat intelligence", "incident response",
                     "security assessment", "attack vector"],
    "contract":     ["parties agree", "terms and conditions", "governing law",
                     "signed by", "consideration", "breach of contract",
                     "indemnification", "limitation of liability"],
    "financial_report": ["revenue", "ebitda", "profit and loss", "balance sheet",
                         "cash flow statement", "earnings per share", "net income",
                         "operating expenses", "fiscal year"],
}


class FileExtractor:

    def extract(self, file_path: str) -> Tuple[str, str]:
        """
        Returns (full_text, document_type_label).
        document_type is a short lowercase label: 'cv', 'medical', 'financial', etc.
        Falls back to 'unknown'.
        """
        ext = os.path.splitext(file_path)[1].lower()
        dispatch = {
            ".pdf":  self._pdf,
            ".docx": self._docx,
            ".xlsx": self._xlsx,
            ".xls":  self._xlsx,
            ".txt":  self._txt,
            ".csv":  self._csv,
        }
        fn = dispatch.get(ext)
        if not fn:
            raise ValueError(
                f"Unsupported file type '{ext}'. "
                f"Supported: PDF, DOCX, XLSX, XLS, TXT, CSV."
            )

        text = fn(file_path)
        if not text or len(text.strip()) < 20:
            raise ValueError(
                "Could not extract readable text from this file. "
                "It may be image-only, password-protected, or corrupt."
            )

        doc_type = self._detect_type(text, file_path)
        logger.info(f"Extracted {len(text):,} chars — detected type: {doc_type}")
        return text, doc_type

    # ── Extractors ────────────────────────────────────────────────────────────

    def _pdf(self, path: str) -> str:
        import fitz
        parts = []
        with fitz.open(path) as doc:
            for i, page in enumerate(doc):
                page_text = page.get_text("text")
                if page_text.strip():
                    parts.append(f"\n--- Page {i + 1} ---\n{page_text}")
                else:
                    # Try block extraction for complex layouts
                    for b in page.get_text("blocks"):
                        if len(b) > 4 and b[6] == 0 and str(b[4]).strip():
                            parts.append(str(b[4]))
        return "\n".join(parts)

    def _docx(self, path: str) -> str:
        import docx as python_docx
        doc = python_docx.Document(path)
        parts = []

        # Paragraphs
        for para in doc.paragraphs:
            if para.text.strip():
                parts.append(para.text)

        # Tables — extract as pipe-delimited rows
        for table in doc.tables:
            for row in table.rows:
                row_cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if row_cells:
                    parts.append(" | ".join(row_cells))

        # Headers and footers sometimes contain document classification labels
        for section in doc.sections:
            for hdr in (section.header, section.footer):
                try:
                    text = hdr.paragraphs[0].text.strip() if hdr.paragraphs else ""
                    if text:
                        parts.append(f"[Header/Footer]: {text}")
                except Exception:
                    pass

        return "\n".join(parts)

    def _xlsx(self, path: str) -> str:
        import openpyxl
        wb = openpyxl.load_workbook(path, data_only=True)
        parts = []
        for sheet in wb.worksheets:
            parts.append(f"\n=== Sheet: {sheet.title} ===")
            for row in sheet.iter_rows(values_only=True):
                cells = [str(c) for c in row if c is not None and str(c).strip()]
                if cells:
                    parts.append(" | ".join(cells))
        return "\n".join(parts)

    def _txt(self, path: str) -> str:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    def _csv(self, path: str) -> str:
        import csv
        parts = []
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for row in csv.reader(f):
                line = " | ".join(c.strip() for c in row if c.strip())
                if line:
                    parts.append(line)
        return "\n".join(parts)

    # ── Document type detection ────────────────────────────────────────────────

    def _detect_type(self, text: str, filepath: str) -> str:
        lower_text = text.lower()
        lower_name = os.path.basename(filepath).lower()

        # Filename has highest priority
        for doc_type in _DOC_TYPE_SIGNALS:
            if doc_type.replace("_", "") in lower_name or doc_type in lower_name:
                return doc_type
        # Common aliases
        if any(k in lower_name for k in ("resume", "cv", "curriculum")):
            return "cv"
        if any(k in lower_name for k in ("payroll", "salary", "hr_")):
            return "hr"
        if any(k in lower_name for k in ("patient", "medical", "clinical", "hospital")):
            return "medical"
        if any(k in lower_name for k in ("bank", "statement", "invoice", "receipt")):
            return "financial"

        # Content-based scoring
        scores: Dict[str, int] = {}
        for doc_type, signals in _DOC_TYPE_SIGNALS.items():
            score = sum(1 for s in signals if s in lower_text)
            if score > 0:
                scores[doc_type] = score

        if not scores:
            return "unknown"
        return max(scores, key=scores.get)