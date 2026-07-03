"""
Pydantic schemas (request/response contracts) for the forecast API.

These are intentionally separate from the SQLAlchemy models in app/db/models.py:
schemas describe the API's shape, ORM models describe the database's shape.
"""

from datetime import datetime
from typing import List, Literal, Optional
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------- #
# Request
# --------------------------------------------------------------------------- #
class ForecastRequest(BaseModel):
    task: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Natural language instruction describing the forecast to generate.",
        examples=[
            "Analyze the financial reports and transcripts for the last three "
            "quarters and provide a qualitative forecast for the upcoming quarter."
        ],
    )
    n_quarters: int = Field(
        default=3,
        ge=1,
        le=8,
        description="Number of most recent quarterly reports to analyze.",
    )

    @field_validator("task")
    @classmethod
    def _task_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("task must not be blank")
        return v.strip()


# --------------------------------------------------------------------------- #
# Response - nested structures
# --------------------------------------------------------------------------- #
class TrendItem(BaseModel):
    name: str
    direction: Literal["up", "down", "flat"]
    explanation: str


class RiskItem(BaseModel):
    description: str
    severity: Literal["low", "medium", "high"]


class OpportunityItem(BaseModel):
    description: str
    confidence: Literal["low", "medium", "high"]


class MarketDataSnapshot(BaseModel):
    """Optional live market data context (MarketDataTool)."""

    ticker: str
    current_price: Optional[float] = None
    currency: Optional[str] = None
    as_of: Optional[str] = None
    note: Optional[str] = None


class ForecastResponse(BaseModel):
    company: str
    horizon: str
    financial_trends: List[TrendItem]
    management_outlook_summary: str
    key_risks: List[RiskItem]
    key_opportunities: List[OpportunityItem]
    reasoning: str
    market_data: Optional[MarketDataSnapshot] = None


# --------------------------------------------------------------------------- #
# Persisted log (for GET endpoints)
# --------------------------------------------------------------------------- #
class ForecastLogOut(BaseModel):
    id: UUID
    request_text: str
    n_quarters: int
    forecast_json: Optional[dict] = None
    status: str
    error_message: Optional[str] = None
    duration_ms: Optional[float] = None
    created_at: datetime

    model_config = {"from_attributes": True}


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_name: str
    version: str
    environment: str
    database: Literal["ok", "unreachable"]


class ErrorResponse(BaseModel):
    error: str
    message: str
    path: Optional[str] = None
