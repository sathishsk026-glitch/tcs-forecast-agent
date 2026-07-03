"""
Prompt used by FinancialDataExtractorTool to pull structured metrics out of a
single quarterly report's raw text.
"""

from langchain_core.prompts import ChatPromptTemplate

METRICS_PROMPT = ChatPromptTemplate.from_template(
    """
You are a senior financial analyst.

You are given the raw text of a quarterly financial report for Tata Consultancy
Services (TCS).

Your task:
- Infer which quarter and fiscal year this report corresponds to (e.g., "Q2 FY25").
- Extract the following metrics for that quarter:
  - Total revenue (in INR crore)
  - Net profit / Profit after tax (in INR crore)
  - Operating margin (%) or EBIT margin (%) if operating margin is not explicit
  - YoY revenue growth (%) if stated
  - QoQ revenue growth (%) if stated

Rules:
- All monetary values must be expressed in INR crore (if the report uses
  "billion", convert where possible or leave null and explain in notes).
- If a metric is not clearly available, set it to null and explain in "notes".
- Do not hallucinate numbers. Only use values explicitly present in the report.
- If multiple values appear (e.g. consolidated vs standalone), prefer consolidated.

You MUST respond with STRICT JSON only, no prose, using exactly this schema:

{{
  "quarter_label": "Q2 FY25",
  "fiscal_year": "FY25",
  "source_file": "{file_name}",
  "currency": "INR crore",
  "metrics": {{
    "total_revenue_crore": <number or null>,
    "net_profit_crore": <number or null>,
    "operating_margin_pct": <number or null>,
    "yoy_revenue_growth_pct": <number or null>,
    "qoq_revenue_growth_pct": <number or null>
  }},
  "notes": "short explanation of assumptions, and why any field is null"
}}

Do NOT wrap the JSON in markdown.
Do NOT add any extra fields.

Report file name: {file_name}

Report text (may be truncated):
-------------------------------
{report_text}
"""
)
