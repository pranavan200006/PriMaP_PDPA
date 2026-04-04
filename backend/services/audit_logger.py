"""Audit Logger — SQLAlchemy-backed log of every document analysis."""

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.orm import DeclarativeBase, Session
from datetime import datetime, timezone
import logging

logger = logging.getLogger(__name__)

_engine = create_engine(
    "sqlite:///audit.db",
    connect_args={"check_same_thread": False},
)


class Base(DeclarativeBase):
    pass


class AnalysisLog(Base):
    __tablename__ = "analysis_logs"
    id                      = Column(Integer, primary_key=True, index=True)
    timestamp               = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    filename                = Column(String, nullable=False)
    file_type               = Column(String)
    risk_score              = Column(Float)
    sensitivity_level       = Column(String)
    total_findings          = Column(Integer)
    breach_alert            = Column(String, default="")
    processing_time_seconds = Column(Float)


def create_tables():
    Base.metadata.create_all(bind=_engine)
    logger.info("Audit log database ready.")


def log_analysis(
    filename: str,
    file_type: str,
    risk_score: float,
    sensitivity_level: str,
    total_findings: int,
    breach_alert: str = "",
    processing_time: float = 0.0,
) -> None:
    try:
        with Session(_engine) as session:
            session.add(AnalysisLog(
                filename=filename,
                file_type=file_type,
                risk_score=risk_score,
                sensitivity_level=sensitivity_level,
                total_findings=total_findings,
                breach_alert=breach_alert,
                processing_time_seconds=processing_time,
            ))
            session.commit()
    except Exception as e:
        logger.error(f"Audit log write failed: {e}")


def get_recent_logs(limit: int = 50):
    with Session(_engine) as session:
        return (
            session.query(AnalysisLog)
            .order_by(AnalysisLog.id.desc())
            .limit(limit)
            .all()
        )


def clear_logs() -> int:
    with Session(_engine) as session:
        count = session.query(AnalysisLog).count()
        session.query(AnalysisLog).delete()
        session.commit()
        return count