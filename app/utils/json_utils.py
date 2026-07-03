"""
Shared helpers for coercing LLM text output into valid JSON.

LLMs occasionally wrap JSON in markdown fences, add stray prose, or emit
near-valid JSON. These helpers centralize the "best effort" cleanup logic so
every tool/agent doesn't reimplement it.
"""

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)


def strip_markdown_fences(raw: str) -> str:
    """Remove ```json ... ``` or ``` ... ``` wrappers if present."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`").strip()
        if text.lower().startswith("json"):
            text = text[4:].strip()
    return text


def extract_outermost_json_object(text: str) -> str:
    """Return the substring between the first '{' and the last '}'."""
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object braces found in text.")
    return text[start : end + 1]


def extract_outermost_json_array(text: str) -> str:
    """Return the substring between the first '[' and the last ']'."""
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON array brackets found in text.")
    return text[start : end + 1]


def safe_json_loads(raw: str, expect: str = "object") -> Any:
    """
    Best-effort JSON parsing with a couple of fallback strategies.

    Args:
        raw: Raw text returned by the LLM.
        expect: "object" or "array" - used to decide the bracket-extraction
            fallback if a direct parse fails.

    Raises:
        json.JSONDecodeError: if all strategies fail.
    """
    text = strip_markdown_fences(raw)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        logger.warning("Direct JSON parse failed, attempting bracket extraction fallback.")

    extractor = extract_outermost_json_array if expect == "array" else extract_outermost_json_object
    candidate = extractor(text)
    return json.loads(candidate)
