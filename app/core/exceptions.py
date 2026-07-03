"""
Custom exception hierarchy for the application, plus the FastAPI exception
handlers that translate them into clean JSON error responses.

Using specific exception types (instead of bare `Exception`) lets the API
layer return meaningful HTTP status codes and messages, and lets calling
code (tests, services) catch precisely what they expect.
"""

import logging

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


class AppBaseException(Exception):
    """Base class for all application-specific exceptions."""

    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_message: str = "An unexpected error occurred."

    def __init__(self, message: str | None = None):
        self.message = message or self.default_message
        super().__init__(self.message)


class DataSourceNotFoundError(AppBaseException):
    """Raised when required input documents (reports/transcripts) are missing."""

    status_code = status.HTTP_404_NOT_FOUND
    default_message = "Required data source was not found."


class DocumentExtractionError(AppBaseException):
    """Raised when a PDF/text document cannot be loaded or parsed."""

    status_code = status.HTTP_422_UNPROCESSABLE_ENTITY
    default_message = "Failed to extract content from the provided document."


class LLMGenerationError(AppBaseException):
    """Raised when the LLM provider fails or returns an unusable response."""

    status_code = status.HTTP_502_BAD_GATEWAY
    default_message = "The language model provider failed to generate a response."


class JSONParsingError(AppBaseException):
    """Raised when the LLM output cannot be parsed/repaired into valid JSON."""

    status_code = status.HTTP_502_BAD_GATEWAY
    default_message = "Failed to parse a structured JSON response from the model."


class VectorStoreError(AppBaseException):
    """Raised when the ChromaDB vector store cannot be built or queried."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_message = "Vector store operation failed."


class ForecastGenerationError(AppBaseException):
    """Raised when the end-to-end forecast pipeline fails."""

    status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
    default_message = "Forecast generation failed."


def register_exception_handlers(app: FastAPI) -> None:
    """Attach global exception handlers to the FastAPI app instance."""

    @app.exception_handler(AppBaseException)
    async def handle_app_exception(request: Request, exc: AppBaseException) -> JSONResponse:
        logger.error(
            "Handled application exception on %s %s: %s",
            request.method,
            request.url.path,
            exc.message,
            exc_info=True,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.__class__.__name__,
                "message": exc.message,
                "path": str(request.url.path),
            },
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        logger.warning(
            "Request validation error on %s %s: %s",
            request.method,
            request.url.path,
            exc.errors(),
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error": "ValidationError",
                "message": "Request validation failed.",
                "details": exc.errors(),
                "path": str(request.url.path),
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        logger.exception(
            "Unhandled exception on %s %s", request.method, request.url.path
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "error": "InternalServerError",
                "message": "An unexpected error occurred. Please check server logs.",
                "path": str(request.url.path),
            },
        )
