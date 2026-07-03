"""
Forecast Service
=================
Sits between the API layer and the agent layer. Responsible for:
  - Running the forecast agent
  - Persisting a `ForecastLog` row for every request (success or failure)
  - Timing the operation
  - Converting/validating the agent's dict output into `ForecastResponse`

Keeping this logic out of the FastAPI route function keeps the endpoint thin
and makes the orchestration independently testable.
"""

import logging
import time
from typing import List, Optional
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.agents.forecast_agent import run_forecast_agent
from app.core.exceptions import AppBaseException, ForecastGenerationError
from app.db.models import ForecastLog, ForecastStatus
from app.schemas.forecast import ForecastLogOut, ForecastResponse

logger = logging.getLogger(__name__)


def generate_and_log_forecast(
    db: Session, task: str, n_quarters: int
) -> ForecastResponse:
    """
    Run the forecast agent for `task`, persist the outcome (success or
    error) to the database, and return a validated `ForecastResponse`.

    Raises:
        AppBaseException subclasses on failure (already logged to DB).
    """
    log_entry = ForecastLog(
        request_text=task,
        n_quarters=n_quarters,
        status=ForecastStatus.SUCCESS,
    )
    db.add(log_entry)
    db.commit()
    db.refresh(log_entry)

    start = time.perf_counter()
    try:
        raw_result = run_forecast_agent(task, n_quarters=n_quarters)
        forecast = ForecastResponse.model_validate(raw_result)

        duration_ms = (time.perf_counter() - start) * 1000
        log_entry.forecast_json = forecast.model_dump(mode="json")
        log_entry.status = ForecastStatus.SUCCESS
        log_entry.duration_ms = duration_ms
        db.add(log_entry)
        db.commit()

        logger.info(
            "Forecast request %s completed successfully in %.1f ms",
            log_entry.id,
            duration_ms,
        )
        return forecast

    except ValidationError as exc:
        duration_ms = (time.perf_counter() - start) * 1000
        error_message = f"Agent output failed schema validation: {exc}"
        _mark_failed(db, log_entry, error_message, duration_ms)
        raise ForecastGenerationError(error_message) from exc

    except AppBaseException as exc:
        duration_ms = (time.perf_counter() - start) * 1000
        _mark_failed(db, log_entry, exc.message, duration_ms)
        raise

    except Exception as exc:
        duration_ms = (time.perf_counter() - start) * 1000
        error_message = f"Unexpected error during forecast generation: {exc}"
        _mark_failed(db, log_entry, error_message, duration_ms)
        raise ForecastGenerationError(error_message) from exc


def _mark_failed(db: Session, log_entry: ForecastLog, error_message: str, duration_ms: float) -> None:
    logger.error("Forecast request %s failed: %s", log_entry.id, error_message)
    log_entry.status = ForecastStatus.ERROR
    log_entry.error_message = error_message
    log_entry.duration_ms = duration_ms
    db.add(log_entry)
    db.commit()


def list_forecast_logs(db: Session, limit: int = 20, offset: int = 0) -> List[ForecastLogOut]:
    rows = (
        db.query(ForecastLog)
        .order_by(ForecastLog.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [ForecastLogOut.model_validate(row) for row in rows]


def get_forecast_log(db: Session, log_id: UUID) -> Optional[ForecastLogOut]:
    row = db.query(ForecastLog).filter(ForecastLog.id == log_id).first()
    return ForecastLogOut.model_validate(row) if row else None
