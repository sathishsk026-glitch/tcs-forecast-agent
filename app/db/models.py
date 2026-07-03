"""
SQLAlchemy ORM models.
"""

import enum
import uuid

from sqlalchemy import Column, DateTime, Enum, Float, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.sql import func

from app.db.base import Base


class ForecastStatus(str, enum.Enum):
    SUCCESS = "success"
    ERROR = "error"


class ForecastLog(Base):
    """
    Audit log of every /forecast request: the input task, the number of
    quarters analyzed, the resulting structured forecast (JSONB), and
    execution metadata (status, timing, errors).
    """

    __tablename__ = "forecast_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)

    request_text = Column(Text, nullable=False)
    n_quarters = Column(Integer, nullable=False, default=3)

    forecast_json = Column(JSONB, nullable=True)

    status = Column(
        Enum(ForecastStatus, name="forecast_status_enum"),
        nullable=False,
        default=ForecastStatus.SUCCESS,
    )
    error_message = Column(Text, nullable=True)

    duration_ms = Column(Float, nullable=True)

    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid only
        return f"<ForecastLog id={self.id} status={self.status} created_at={self.created_at}>"
