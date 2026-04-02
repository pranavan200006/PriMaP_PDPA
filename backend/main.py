# backend/main.py

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import shutil, os, uuid, time

from services.file_extractor import FileExtractor
from services.layer1_pattern_matcher import Layer1PatternMatcher
from services.layer2_nlp_analyzer import Layer2NLPAnalyzer
from services.layer3_risk_scorer import Layer3RiskScorer
from services.audit_logger import create_tables, log_analysis, get_recent_logs

# ── App initialization ──────────────────────────────────────────────────────
app = FastAPI(
    title="Document Sensitivity Analyzer API",
    description="AI-powered document sensitivity detection using NLP and ML",
    version="1.0.0"
)

# CORS allows your React frontend (running on port 3000) to talk to
# this backend (running on port 8000). Without this, browsers block the request.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Allowed file types and their size limit (10MB)
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".xlsx", ".txt"}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10MB

# ── Service initialization ──────────────────────────────────────────────────
# These run ONCE when the server starts.
# Loading AI models is slow (30-60 seconds), so we load them at startup
# and reuse them for every request — not reload them each time.
print("Initializing services... please wait.")

extractor = FileExtractor()
layer1    = Layer1PatternMatcher("data/sensitive_keywords.json")
layer2    = Layer2NLPAnalyzer()   # This takes 1-2 minutes on first run
layer3    = Layer3RiskScorer()

# Create the audit log database table if it doesn't exist
create_tables()

UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

print("All services ready. API is live.")

# ── Routes ──────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"message": "Document Sensitivity Analyzer API is running."}


@app.post("/analyze")
async def analyze_document(file: UploadFile = File(...)):
    """
    Main analysis endpoint.
    Accepts any supported document, runs it through all 3 layers,
    and returns a complete risk report.
    """
    start_time = time.time()

    # ── Validate the uploaded file ─────────────────────────────────────────
    extension = os.path.splitext(file.filename)[1].lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"File type '{extension}' is not supported. "
                   f"Please upload: PDF, DOCX, XLSX, or TXT."
        )

    # Read file into memory to check its size before saving
    file_content = await file.read()
    if len(file_content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="File is too large. Maximum allowed size is 10MB."
        )

    # Save file temporarily for processing
    # We use a UUID to prevent filename collisions if multiple users
    # upload files at the same time
    file_id = str(uuid.uuid4())
    temp_path = os.path.join(UPLOAD_DIR, f"{file_id}{extension}")

    try:
        with open(temp_path, "wb") as buffer:
            buffer.write(file_content)

        # ── THE THREE-LAYER PIPELINE ───────────────────────────────────────

        # Layer 1: Fast regex and keyword detection
        text = extractor.extract(temp_path)
        layer1_findings = layer1.analyze(text)

        # Layer 2: NLP context enrichment
        # (makes Layer 1 findings smarter + adds NER-discovered entities)
        nlp_findings = layer2.analyze(text, layer1_findings)

        # Layer 3: Risk score calculation and report generation
        report = layer3.calculate(nlp_findings)

        # ── Record in audit log ────────────────────────────────────────────
        processing_time = time.time() - start_time
        log_analysis(
            filename=file.filename,
            file_type=extension,
            risk_score=report.total_score,
            sensitivity_level=report.sensitivity_level,
            total_findings=report.total_findings_count,
            breach_alert=report.data_breach_alert or "",
            processing_time=processing_time
        )

        # ── Build and return the API response ─────────────────────────────
        return {
            "status": "success",
            "filename": file.filename,
            "processing_time_seconds": round(processing_time, 2),
            "risk_score": report.total_score,
            "sensitivity_level": report.sensitivity_level,
            "color_code": report.color_code,
            "summary": report.summary,
            "data_breach_alert": report.data_breach_alert,
            "recommendations": report.recommendations,
            "category_breakdown": report.breakdown,
            "top_findings": [
                {
                    "entity_type": f.entity_type,
                    "category": f.category,
                    "matched_text": f.matched_text,
                    "base_score": f.base_score,
                    "context_confidence_percent": round(f.context_score * 100, 1),
                    "adjusted_score": round(f.final_score, 1),
                    "occurrences": f.count,
                    "context_snippet": f.context_snippet
                }
                for f in report.top_findings
            ],
            "total_sensitive_items_found": report.total_findings_count
        }

    except ValueError as e:
        # Validation errors (bad file type, no text extracted, etc.)
        raise HTTPException(status_code=422, detail=str(e))

    except Exception as e:
        # Unexpected errors — log them but don't expose internals to the client
        print(f"Unexpected error analyzing {file.filename}: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during analysis. Please try again."
        )

    finally:
        # ALWAYS delete the temp file — never store PII on disk longer than needed
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.get("/audit-logs")
def get_audit_logs():
    """Returns the 50 most recent document analysis records."""
    logs = get_recent_logs(50)
    return {
        "logs": [
            {
                "id": log.id,
                "timestamp": log.timestamp.isoformat(),
                "filename": log.filename,
                "file_type": log.file_type,
                "risk_score": log.risk_score,
                "sensitivity_level": log.sensitivity_level,
                "total_findings": log.total_findings,
                "breach_alert": log.breach_alert,
                "processing_time": log.processing_time_seconds
            }
            for log in logs
        ]
    }


@app.get("/health")
def health_check():
    return {"status": "healthy", "version": "1.0.0"}