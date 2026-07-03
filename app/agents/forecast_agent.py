"""
Forecast Agent
==============
Orchestrates the end-to-end reasoning chain:

    1. FinancialDataExtractorTool  -> structured metrics JSON (last N quarters)
    2. QualitativeAnalysisTool     -> RAG-derived qualitative insights JSON
    3. MarketDataTool (optional)   -> live market price snapshot JSON
    4. Master LLM reasoning pass   -> strict JSON ForecastResponse
    5. JSON repair pass (if step 4's output isn't valid JSON)

This module contains no FastAPI/DB concerns; it is a pure "agent" that takes
a task string and returns a plain dict conforming to `ForecastResponse`.
"""

import json
import logging
from typing import Any, Dict

from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import settings
from app.core.exceptions import ForecastGenerationError, JSONParsingError, LLMGenerationError
from app.prompts.forecast_prompt import FORECAST_PROMPT, FORECAST_REPAIR_PROMPT, FORECAST_SCHEMA_HINT
from app.tools.financial_extractor import financial_data_extractor_tool
from app.tools.market_data import market_data_tool
from app.tools.qualitative_analysis import qualitative_analysis_tool
from app.utils.json_utils import safe_json_loads

logger = logging.getLogger(__name__)

_reasoning_llm = ChatGoogleGenerativeAI(
    model=settings.GEMINI_CHAT_MODEL,
    temperature=settings.LLM_TEMPERATURE_REASONING,
    timeout=settings.LLM_REQUEST_TIMEOUT_SECONDS,
    max_retries=settings.LLM_MAX_RETRIES,
)


def _call_financial_tool(n_quarters: int) -> str:
    logger.info("Invoking FinancialDataExtractorTool (n_quarters=%d)", n_quarters)
    return financial_data_extractor_tool.invoke({"n_quarters": n_quarters})


def _call_qualitative_tool() -> str:
    logger.info("Invoking QualitativeAnalysisTool")
    return qualitative_analysis_tool.invoke({})


def _call_market_data_tool() -> str:
    logger.info("Invoking MarketDataTool")
    try:
        return market_data_tool.invoke({"ticker": settings.MARKET_DATA_TICKER})
    except Exception as exc:  # pragma: no cover - defensive; tool itself shouldn't raise
        logger.warning("MarketDataTool invocation failed, continuing without it: %s", exc)
        return json.dumps({})


def _repair_json(raw_content: str) -> Dict[str, Any]:
    """Ask the LLM to repair its own malformed JSON output."""
    logger.warning("Primary forecast output was not valid JSON; attempting repair pass.")
    repair_messages = FORECAST_REPAIR_PROMPT.format_messages(
        schema_hint=FORECAST_SCHEMA_HINT,
        broken=raw_content,
    )
    try:
        repair_response = _reasoning_llm.invoke(repair_messages)
    except Exception as exc:
        raise LLMGenerationError(f"LLM repair call failed: {exc}") from exc

    fixed = (repair_response.content or "").strip()
    try:
        return safe_json_loads(fixed, expect="object")
    except (json.JSONDecodeError, ValueError) as exc:
        raise JSONParsingError(
            f"Failed to parse forecast JSON even after a repair pass: {exc}"
        ) from exc


def run_forecast_agent(task_description: str, n_quarters: int = 3) -> Dict[str, Any]:
    """
    Orchestrate the full multi-tool reasoning chain and return a dict
    conforming to the `ForecastResponse` schema.

    Raises:
        ForecastGenerationError, LLMGenerationError, JSONParsingError,
        DataSourceNotFoundError, DocumentExtractionError, VectorStoreError
    """
    try:
        financial_metrics_json = _call_financial_tool(n_quarters)
        qualitative_json = _call_qualitative_tool()
        market_data_json = (
            _call_market_data_tool() if settings.ENABLE_MARKET_DATA_TOOL else json.dumps({})
        )
    except Exception:
        # Let specific, already-typed exceptions (DataSourceNotFoundError, etc.)
        # propagate as-is so the API layer can return the right status code.
        raise

    messages = FORECAST_PROMPT.format_messages(
        schema_hint=FORECAST_SCHEMA_HINT,
        user_task=task_description,
        financial_metrics_json=financial_metrics_json,
        qualitative_json=qualitative_json,
        market_data_json=market_data_json,
    )

    logger.info("Invoking master reasoning LLM (%s) to synthesize forecast.", settings.GEMINI_CHAT_MODEL)
    try:
        response = _reasoning_llm.invoke(messages)
    except Exception as exc:
        raise LLMGenerationError(f"LLM call failed during forecast synthesis: {exc}") from exc

    raw_content = (response.content or "").strip()

    try:
        result = safe_json_loads(raw_content, expect="object")
    except (json.JSONDecodeError, ValueError):
        try:
            result = _repair_json(raw_content)
        except (LLMGenerationError, JSONParsingError) as exc:
            raise ForecastGenerationError(str(exc)) from exc

    if not isinstance(result, dict):
        raise ForecastGenerationError("Forecast output was valid JSON but not a JSON object.")

    logger.info("Forecast successfully generated for task: %.80s...", task_description)
    return result
