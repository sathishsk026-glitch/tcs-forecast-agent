"""
Forecast API endpoints.
"""

import logging
from typing import List
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_db
from app.schemas.forecast import ForecastLogOut, ForecastRequest, ForecastResponse
from app.services.forecast_service import (
    generate_and_log_forecast,
    get_forecast_log,
    list_forecast_logs,
)

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post(
    "/forecast",
    response_model=ForecastResponse,
    status_code=status.HTTP_200_OK,
    summary="Generate a qualitative business forecast for TCS",
    description=(
        "Runs the multi-tool agent (FinancialDataExtractorTool + "
        "QualitativeAnalysisTool + optional MarketDataTool), synthesizes the "
        "results with an LLM, and returns a strict, structured JSON forecast. "
        "Every request and its outcome is logged to PostgreSQL."
    ),
    responses={
        404: {"description": "Required report/transcript data not found."},
        422: {"description": "Validation error or document extraction failure."},
        502: {"description": "The LLM provider failed or returned invalid output."},
        500: {"description": "Unexpected internal error."},
    },
)
def generate_forecast(
    payload: ForecastRequest,
    db: Session = Depends(get_db),
) -> ForecastResponse:
    logger.info(
        "Received forecast request (n_quarters=%d): %.100s...",
        payload.n_quarters,
        payload.task,
    )
    return generate_and_log_forecast(db=db, task=payload.task, n_quarters=payload.n_quarters)


@router.get(
    "/forecast/logs",
    response_model=List[ForecastLogOut],
    summary="List past forecast requests",
    description="Returns the most recent forecast requests logged to PostgreSQL.",
)
def get_forecast_logs(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> List[ForecastLogOut]:
    return list_forecast_logs(db=db, limit=limit, offset=offset)


@router.get(
    "/forecast/logs/{log_id}",
    response_model=ForecastLogOut,
    summary="Get a single forecast request by ID",
)
def get_forecast_log_by_id(log_id: UUID, db: Session = Depends(get_db)) -> ForecastLogOut:
    log = get_forecast_log(db=db, log_id=log_id)
    if log is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Forecast log not found.")
    return log
