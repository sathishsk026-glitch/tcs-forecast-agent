"""
Health check endpoint - used by load balancers / orchestrators / Postman
smoke tests to verify the service and its database connection are alive.
"""

import logging

from fastapi import APIRouter

from app.core.config import settings
from app.db.session import check_db_connection
from app.schemas.forecast import HealthResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Reports application status and database connectivity.",
)
def health_check() -> HealthResponse:
    db_ok = check_db_connection()
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        database="ok" if db_ok else "unreachable",
    )
