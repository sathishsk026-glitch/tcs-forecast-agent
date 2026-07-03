"""
Aggregates all v1 endpoint routers into a single APIRouter mounted by main.py.
"""

from fastapi import APIRouter

from app.api.v1.endpoints import forecast, health

api_router = APIRouter()
api_router.include_router(health.router, tags=["Health"])
api_router.include_router(forecast.router, tags=["Forecast"])
