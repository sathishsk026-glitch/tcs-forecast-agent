"""
Application-wide logging configuration.

Call `configure_logging()` once, at application startup (see app/main.py).
Every module then does `logger = logging.getLogger(__name__)` and logs
normally; output goes to both the console and a rotating log file.
"""

import logging
import logging.config
import os

from app.core.config import settings


def configure_logging() -> None:
    os.makedirs(settings.LOG_DIR, exist_ok=True)
    log_file_path = os.path.join(settings.LOG_DIR, settings.LOG_FILE_NAME)

    text_format = (
        "%(asctime)s | %(levelname)-8s | %(name)s | "
        "%(filename)s:%(lineno)d | %(message)s"
    )

    logging_config = {
        "version": 1,
        "disable_existing_loggers": False,
        "formatters": {
            "standard": {
                "format": text_format,
                "datefmt": "%Y-%m-%d %H:%M:%S",
            },
        },
        "handlers": {
            "console": {
                "class": "logging.StreamHandler",
                "level": settings.LOG_LEVEL,
                "formatter": "standard",
            },
            "file": {
                "class": "logging.handlers.RotatingFileHandler",
                "level": settings.LOG_LEVEL,
                "formatter": "standard",
                "filename": log_file_path,
                "maxBytes": 10 * 1024 * 1024,  # 10 MB
                "backupCount": 5,
                "encoding": "utf-8",
            },
        },
        "root": {
            "level": settings.LOG_LEVEL,
            "handlers": ["console", "file"],
        },
        "loggers": {
            # Keep third-party libraries quieter unless we're debugging.
            "uvicorn.access": {"level": "INFO", "propagate": True},
            "httpx": {"level": "WARNING", "propagate": True},
            "chromadb": {"level": "WARNING", "propagate": True},
            "urllib3": {"level": "WARNING", "propagate": True},
        },
    }

    logging.config.dictConfig(logging_config)
    logging.getLogger(__name__).info(
        "Logging configured (level=%s, file=%s, environment=%s)",
        settings.LOG_LEVEL,
        log_file_path,
        settings.ENVIRONMENT,
    )
