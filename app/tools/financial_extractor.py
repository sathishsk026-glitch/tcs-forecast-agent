"""
FinancialDataExtractorTool
===========================
A LangChain tool that reads the most recent N quarterly financial report
PDFs from `settings.REPORTS_DIR`, sends each one to an LLM with a strict
extraction prompt, and returns a JSON array of structured metrics.
"""

import json
import logging
import os
from typing import Any, Dict, List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import settings
from app.core.exceptions import DataSourceNotFoundError, DocumentExtractionError, LLMGenerationError
from app.prompts.metrics_prompt import METRICS_PROMPT
from app.utils.json_utils import safe_json_loads

logger = logging.getLogger(__name__)

REQUIRED_METRIC_KEYS = [
    "total_revenue_crore",
    "net_profit_crore",
    "operating_margin_pct",
    "yoy_revenue_growth_pct",
    "qoq_revenue_growth_pct",
]

_extraction_llm = ChatGoogleGenerativeAI(
    model=settings.GEMINI_EXTRACTION_MODEL,
    temperature=settings.LLM_TEMPERATURE_EXTRACTION,
    timeout=settings.LLM_REQUEST_TIMEOUT_SECONDS,
    max_retries=settings.LLM_MAX_RETRIES,
)


def _get_latest_report_files(n_quarters: int) -> List[str]:
    """
    Return up to `n_quarters` most recent PDF files from the reports
    directory, sorted by filename descending (filenames are expected to
    encode the quarter, e.g. TCS_Q3_FY25_results.pdf).
    """
    reports_dir = settings.REPORTS_DIR
    if not os.path.exists(reports_dir):
        raise DataSourceNotFoundError(
            f"Reports directory not found: '{reports_dir}'. "
            "Create it and place TCS quarterly financial report PDFs there."
        )

    files = [
        f for f in os.listdir(reports_dir)
        if f.lower().endswith(".pdf") and not f.startswith("~")
    ]

    if not files:
        raise DataSourceNotFoundError(
            f"No report PDFs found in '{reports_dir}'. "
            "Add at least one TCS quarterly report PDF."
        )

    files = sorted(files, reverse=True)[:n_quarters]
    logger.info("Selected %d report file(s) for extraction: %s", len(files), files)
    return [os.path.join(reports_dir, f) for f in files]


def _extract_metrics_from_pdf(path: str) -> Dict[str, Any]:
    """Load a single PDF, extract text, call the LLM, and enforce the JSON schema."""
    file_name = os.path.basename(path)

    try:
        loader = PyPDFLoader(path)
        pages = loader.load()
        full_text = "\n\n".join(p.page_content for p in pages)
    except Exception as exc:
        raise DocumentExtractionError(
            f"Failed to load/parse PDF '{file_name}': {exc}"
        ) from exc

    if not full_text.strip():
        raise DocumentExtractionError(
            f"No extractable text found in '{file_name}'. It may be a scanned "
            "image PDF that requires OCR."
        )

    truncated_text = full_text[: settings.MAX_REPORT_TEXT_CHARS]

    messages = METRICS_PROMPT.format_messages(
        file_name=file_name,
        report_text=truncated_text,
    )

    try:
        response = _extraction_llm.invoke(messages)
    except Exception as exc:
        raise LLMGenerationError(
            f"LLM call failed while extracting metrics from '{file_name}': {exc}"
        ) from exc

    raw = (response.content or "").strip()

    try:
        parsed = safe_json_loads(raw, expect="object")
    except (json.JSONDecodeError, ValueError) as exc:
        logger.error("Could not parse metrics JSON for %s: %s", file_name, exc)
        parsed = {}

    parsed.setdefault("quarter_label", None)
    parsed.setdefault("fiscal_year", None)
    parsed.setdefault("source_file", file_name)
    parsed.setdefault("currency", "INR crore")
    parsed.setdefault("metrics", {})
    metrics = parsed["metrics"]
    for key in REQUIRED_METRIC_KEYS:
        metrics.setdefault(key, None)
    parsed.setdefault("notes", "")

    return parsed


@tool("FinancialDataExtractorTool")
def financial_data_extractor_tool(n_quarters: int = 3) -> str:
    """
    Extract structured financial metrics from the last N quarterly TCS reports.

    Looks into the configured reports directory for PDF files, picks the
    latest N by filename, and returns a JSON array string where each element
    has the schema:

    {
      "quarter_label": "...",
      "fiscal_year": "...",
      "source_file": "...",
      "currency": "INR crore",
      "metrics": {
        "total_revenue_crore": <number or null>,
        "net_profit_crore": <number or null>,
        "operating_margin_pct": <number or null>,
        "yoy_revenue_growth_pct": <number or null>,
        "qoq_revenue_growth_pct": <number or null>
      },
      "notes": "..."
    }
    """
    report_paths = _get_latest_report_files(n_quarters)
    results: List[Dict[str, Any]] = []

    for path in report_paths:
        file_name = os.path.basename(path)
        try:
            metrics = _extract_metrics_from_pdf(path)
            results.append(metrics)
        except (DocumentExtractionError, LLMGenerationError) as exc:
            # Keep going for the remaining reports; record the failure inline
            # so the forecast agent still has partial context and can note
            # the gap in its reasoning.
            logger.warning("Skipping report '%s' due to error: %s", file_name, exc)
            results.append(
                {
                    "quarter_label": None,
                    "fiscal_year": None,
                    "source_file": file_name,
                    "currency": "INR crore",
                    "metrics": {key: None for key in REQUIRED_METRIC_KEYS},
                    "notes": f"Failed to extract metrics from this report: {exc}",
                }
            )

    return json.dumps(results, ensure_ascii=False)
