"""
Master prompt that combines structured financial metrics + qualitative RAG
insights (+ optional live market data) into a single forecasting reasoning
pass for the LLM. This is the "master prompt" referenced in the README.
"""

from langchain_core.prompts import ChatPromptTemplate

FORECAST_SCHEMA_HINT = """
{
  "company": "TCS",
  "horizon": "next quarter",
  "financial_trends": [
    {
      "name": "string",
      "direction": "up" | "down" | "flat",
      "explanation": "string"
    }
  ],
  "management_outlook_summary": "string",
  "key_risks": [
    { "description": "string", "severity": "low" | "medium" | "high" }
  ],
  "key_opportunities": [
    { "description": "string", "confidence": "low" | "medium" | "high" }
  ],
  "reasoning": "string",
  "market_data": {
    "ticker": "string",
    "current_price": <number or null>,
    "currency": "string or null",
    "as_of": "string or null",
    "note": "string or null"
  }
}
"""

FORECAST_PROMPT = ChatPromptTemplate.from_template(
    """
You are a senior equity research analyst focused on Tata Consultancy Services (TCS).

You will be given:

1) financial_metrics_json:
   - A JSON array where each element has:
     {{
       "quarter_label": "Q2 FY25",
       "fiscal_year": "FY25",
       "source_file": "...",
       "currency": "INR crore",
       "metrics": {{
         "total_revenue_crore": <number or null>,
         "net_profit_crore": <number or null>,
         "operating_margin_pct": <number or null>,
         "yoy_revenue_growth_pct": <number or null>,
         "qoq_revenue_growth_pct": <number or null>
       }},
       "notes": "..."
     }}

2) qualitative_json:
   - A JSON object with:
     {{
       "themes": [...],
       "management_sentiment": {{
         "overall_tone": "positive" | "neutral" | "negative",
         "evidence": [ ... ]
       }},
       "forward_looking_statements": [...],
       "opportunities": [...],
       "risks": [...]
     }}

3) market_data_json (optional, may be an empty object if unavailable):
   - {{
       "ticker": "TCS.NS",
       "current_price": <number or null>,
       "currency": "INR",
       "as_of": "..."
     }}

4) user_task:
   - A natural language instruction describing the analysis requested
     (e.g., "Analyze the last three quarters and provide a qualitative
     forecast for next quarter").

Your job:
- Carefully read and synthesize the financial metrics across quarters.
- Identify key trends: revenue (growing/declining/flat), profitability
  (net profit, operating margin), and growth dynamics (YoY, QoQ).
- Combine this with qualitative insights: management sentiment, recurring
  themes, forward-looking guidance, and risks/opportunities mentioned.
- If market_data_json is provided, use it only as supporting context (do not
  base the whole forecast on price alone).

You MUST produce a structured forecast for the next quarter using EXACTLY
this JSON schema (include "market_data" only if market_data_json was
provided and non-empty; otherwise omit the key entirely):

{schema_hint}

STRICT RULES:
- "direction" must be one of: "up", "down", "flat".
- "severity" must be one of: "low", "medium", "high".
- "confidence" must be one of: "low", "medium", "high".
- You must not hallucinate specific numeric values not present in
  financial_metrics_json or market_data_json.
- You may qualitatively summarize direction even if some numeric fields are
  null, but mention that uncertainty in the reasoning.
- Do NOT add extra top-level fields beyond the schema above.
- Do NOT wrap JSON in markdown.
- Respond with JSON ONLY.

User task:
==========
{user_task}

financial_metrics_json:
========================
{financial_metrics_json}

qualitative_json:
=================
{qualitative_json}

market_data_json:
==================
{market_data_json}
"""
)

FORECAST_REPAIR_PROMPT = ChatPromptTemplate.from_template(
    """
You will be given a model output that is supposed to be JSON but may be invalid.

Your job:
- Fix it so that it becomes valid JSON strictly following this schema:

{schema_hint}

Return ONLY valid JSON. Do not add comments or markdown.

Broken JSON:
------------
{broken}
"""
)
