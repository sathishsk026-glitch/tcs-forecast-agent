"""
Declarative base for all SQLAlchemy ORM models.

Kept in its own module (separate from session.py) to avoid circular imports:
models import Base from here, session.py imports models for metadata
registration, and Alembic (if added later) can import Base cleanly too.
"""

from sqlalchemy.orm import declarative_base

Base = declarative_base()
