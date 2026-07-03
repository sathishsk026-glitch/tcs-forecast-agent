"""
MarketDataTool (optional bonus, per assignment "Optional, not Necessary")
===========================================================================
Fetches a lightweight live market data snapshot (current stock price) for
TCS to be incorporated as extra context in the forecast. Failures here are
non-fatal: the forecast still proceeds without market data if this tool
cannot reach the data provider.
"""

import json
import logging
from datetime import datetime, timezone
from typing import Any, Dict

from langchain_core.tools import tool

from app.core.config import settings

logger = logging.getLogger(__name__)


def _fetch_snapshot(ticker: str) -> Dict[str, Any]:
    try:
        import yfinance as yf
    except ImportError:
        return {
            "ticker": ticker,
            "current_price": None,
            "currency": None,
            "as_of": None,
            "note": "yfinance is not installed; market data unavailable.",
        }

    try:
        stock = yf.Ticker(ticker)
        fast_info = getattr(stock, "fast_info", None)
        price = None
        currency = None

        if fast_info:
            price = getattr(fast_info, "last_price", None) or fast_info.get("last_price")
            currency = getattr(fast_info, "currency", None) or fast_info.get("currency")

        if price is None:
            history = stock.history(period="1d")
            if not history.empty:
                price = float(history["Close"].iloc[-1])

        return {
            "ticker": ticker,
            "current_price": round(float(price), 2) if price is not None else None,
            "currency": currency or "INR",
            "as_of": datetime.now(timezone.utc).isoformat(),
            "note": None if price is not None else "Price unavailable from provider.",
        }
    except Exception as exc:
        logger.warning("MarketDataTool failed to fetch data for %s: %s", ticker, exc)
        return {
            "ticker": ticker,
            "current_price": None,
            "currency": None,
            "as_of": None,
            "note": f"Failed to fetch live market data: {exc}",
        }


@tool("MarketDataTool")
def market_data_tool(ticker: str = settings.MARKET_DATA_TICKER) -> str:
    """
    Fetch a live market data snapshot (current stock price) for the given
    ticker (defaults to TCS on the NSE: 'TCS.NS'). Returns a JSON string.
    This tool is optional context for the forecast and never raises: on
    failure it returns a JSON object explaining why data is unavailable.
    """
    snapshot = _fetch_snapshot(ticker)
    return json.dumps(snapshot, ensure_ascii=False)
