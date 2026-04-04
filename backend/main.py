"""
Document Sensitivity Analyzer API v3.0
FastAPI backend — spaCy + BERT NER + BART zero-shot classification
"""

import os
import uuid
import time
import logging

from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from services.file_extractor         import FileExtractor
from services.layer1_pattern_matcher import Layer1PatternMatcher
from services.layer2_nlp_analyzer    import Layer2NLPAnalyzer
from services.layer3_risk_scorer     import Layer3RiskScorer
from services.audit_logger           import create_tables, log_analysis, get_recent_logs, clear_logs

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Document Sensitivity Analyzer",
    description=(
        "AI-powered document sensitivity detection using spaCy NER, "
        "BERT NER, and BART zero-shot classification. "
        "Three-layer pipeline: pattern matching → NLP analysis → risk scoring."
    ),
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173", "http://localhost:5174"],
    allow_methods=["*"],
    allow_headers=["*"],
)

ALLOWED_EXTENSIONS  = {".pdf", ".docx", ".xlsx", ".xls", ".txt", ".csv"}
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024   # 20 MB
UPLOAD_DIR          = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# ── Service initialisation ────────────────────────────────────────────────────
logger.info("=" * 60)
logger.info("Initialising Document Sensitivity Analyzer v3.0 …")
logger.info("=" * 60)

extractor = FileExtractor()
layer1    = Layer1PatternMatcher("data/sensitive_keywords.json")
layer2    = Layer2NLPAnalyzer()      # loads spaCy + BERT + BART (~3-5 min first run)
layer3    = Layer3RiskScorer()
create_tables()

logger.info("All services ready. API is live on http://127.0.0.1:8000")


# ── Global error handler ──────────────────────────────────────────────────────
@app.exception_handler(Exception)
async def global_error_handler(request: Request, exc: Exception):
    logger.error(f"Unhandled error [{request.url}]: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred. Please try again."},
    )


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/", tags=["Health"])
def root():
    return {
        "status": "running",
        "version": "3.0.0",
        "models": ["spaCy en_core_web_lg", "dslim/bert-base-NER", "facebook/bart-large-mnli"],
        "supported_formats": list(ALLOWED_EXTENSIONS),
    }


@app.get("/health", tags=["Health"])
def health():
    return {"status": "healthy", "version": "3.0.0"}


@app.post("/analyze", tags=["Analysis"])
async def analyze_document(file: UploadFile = File(...)):
    """
    Analyze a document for sensitive content.

    Supported formats: PDF, DOCX, XLSX, XLS, TXT, CSV (max 20 MB).

    Returns a complete risk report with:
    - Risk score 0-100
    - Sensitivity level: LOW / MEDIUM / HIGH
    - Category breakdown
    - Top findings with context snippets
    - Actionable recommendations
    - Score explanation for audit purposes
    """
    start = time.time()

    # ── Validate extension ────────────────────────────────────────────────────
    filename = file.filename or "unnamed"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type '{ext}' is not supported. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}.",
        )

    # ── Read file ─────────────────────────────────────────────────────────────
    content = await file.read()
    if len(content) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Maximum is {MAX_FILE_SIZE_BYTES // (1024*1024)} MB.",
        )

    # ── Save to temp dir ──────────────────────────────────────────────────────
    temp_path = os.path.join(UPLOAD_DIR, f"{uuid.uuid4()}{ext}")
    try:
        with open(temp_path, "wb") as buf:
            buf.write(content)

        # ── LAYER 0 — Extract ─────────────────────────────────────────────────
        text, doc_type = extractor.extract(temp_path)
        logger.info(f"[{filename}] Extracted {len(text):,} chars | type={doc_type}")

        # ── LAYER 1 — Pattern matching ────────────────────────────────────────
        l1_findings = layer1.analyze(text)
        logger.info(f"[{filename}] L1: {len(l1_findings)} finding types")

        # ── LAYER 2 — NLP (spaCy + BERT + BART) ──────────────────────────────
        nlp_findings = layer2.analyze(text, l1_findings, doc_type)
        logger.info(f"[{filename}] L2: {len(nlp_findings)} enriched findings")

        # ── LAYER 3 — Risk scoring ────────────────────────────────────────────
        report = layer3.calculate(nlp_findings, filename=filename, document_type=doc_type)
        elapsed = round(time.time() - start, 2)
        logger.info(
            f"[{filename}] DONE — score={report.total_score} "
            f"level={report.sensitivity_level} time={elapsed}s"
        )

        # ── Audit log ─────────────────────────────────────────────────────────
        log_analysis(
            filename=filename,
            file_type=ext,
            risk_score=report.total_score,
            sensitivity_level=report.sensitivity_level,
            total_findings=report.total_findings_count,
            breach_alert=report.data_breach_alert or "",
            processing_time=elapsed,
        )

        # ── Build response ────────────────────────────────────────────────────
        return {
            "status":                    "success",
            "filename":                  filename,
            "detected_document_type":    report.detected_document_type,
            "processing_time_seconds":   elapsed,
            "risk_score":                report.total_score,
            "sensitivity_level":         report.sensitivity_level,
            "color_code":                report.color_code,
            "summary":                   report.summary,
            "score_explanation":         report.score_explanation,
            "data_breach_alert":         report.data_breach_alert,
            "recommendations":           report.recommendations,
            "category_breakdown":        report.breakdown,
            "top_findings": [
                {
                    "entity_type":             f.entity_type,
                    "category":                f.category,
                    "source":                  f.source,
                    "matched_text":            f.matched_text,
                    "base_score":              f.base_score,
                    "context_confidence_pct":  round(f.context_score * 100, 1),
                    "adjusted_score":          round(f.final_score, 1),
                    "occurrences":             f.count,
                    "context_snippet":         f.context_snippet,
                }
                for f in report.top_findings
            ],
            "total_sensitive_items_found": report.total_findings_count,
        }

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Pipeline error [{filename}]: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail="Analysis failed unexpectedly. Please try again.",
        )
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.get("/audit-logs", tags=["Audit"])
def get_audit_logs(limit: int = Query(default=50, ge=1, le=500)):
    """Returns the most recent document analysis records."""
    logs = get_recent_logs(limit)
    return {
        "total":  len(logs),
        "logs": [
            {
                "id":                 log.id,
                "timestamp":          log.timestamp.isoformat(),
                "filename":           log.filename,
                "file_type":          log.file_type,
                "risk_score":         log.risk_score,
                "sensitivity_level":  log.sensitivity_level,
                "total_findings":     log.total_findings,
                "breach_alert":       log.breach_alert,
                "processing_time":    log.processing_time_seconds,
            }
            for log in logs
        ],
    }


@app.delete("/audit-logs", tags=["Audit"])
def delete_audit_logs():
    """Clear all audit log records."""
    cleared = clear_logs()
    return {"cleared": cleared, "message": f"Removed {cleared} log records."}