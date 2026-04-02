# backend/services/audit_logger.py

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

# SQLite is a simple file-based database — perfect for a project.
# The database will be saved as a file called audit.db in your backend folder.
DATABASE_URL = "sqlite:///./audit.db"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class AuditLog(Base):
    """
    Every document analysis is recorded here permanently.
    This is a core cybersecurity requirement — you need to know
    who analyzed what, when, and what the result was.
    """
    __tablename__ = "audit_logs"

    id              = Column(Integer, primary_key=True, index=True)
    timestamp       = Column(DateTime, default=datetime.utcnow)
    filename        = Column(String(255))
    file_type       = Column(String(20))
    risk_score      = Column(Float)
    sensitivity_level = Column(String(10))
    total_findings  = Column(Integer)
    breach_alert    = Column(Text, nullable=True)
    processing_time_seconds = Column(Float)

def create_tables():
    """Creates the database table if it doesn't exist yet."""
    Base.metadata.create_all(bind=engine)

def log_analysis(
    filename: str,
    file_type: str,
    risk_score: float,
    sensitivity_level: str,
    total_findings: int,
    breach_alert: str,
    processing_time: float
):
    """Saves one analysis result to the audit log database."""
    db = SessionLocal()
    try:
        log_entry = AuditLog(
            filename=filename,
            file_type=file_type,
            risk_score=risk_score,
            sensitivity_level=sensitivity_level,
            total_findings=total_findings,
            breach_alert=breach_alert,
            processing_time_seconds=round(processing_time, 3)
        )
        db.add(log_entry)
        db.commit()
    finally:
        db.close()

def get_recent_logs(limit: int = 50):
    """Retrieves the most recent analysis logs for the dashboard."""
    db = SessionLocal()
    try:
        return db.query(AuditLog).order_by(
            AuditLog.timestamp.desc()
        ).limit(limit).all()
    finally:
        db.close()