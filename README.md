# TCS Financial Forecast Agent (v2 — Production-Ready)

AI agent that reads TCS quarterly financial reports and earnings call
transcripts, and produces a structured, machine-readable business outlook
forecast — served via a FastAPI backend with PostgreSQL logging.

**Stack:** FastAPI · LangChain · Google Gemini · PostgreSQL (SQLAlchemy ORM) · ChromaDB · Python 3.11+

---

## 1. Project Overview

The service exposes a single primary capability: given a natural-language
task ("analyze the last 3 quarters and forecast next quarter"), it:

1. **Extracts structured financial metrics** from the most recent N quarterly
   report PDFs (`FinancialDataExtractorTool`).
2. **Performs RAG-based qualitative analysis** over 2–3 earnings call
   transcripts using ChromaDB + Google Gemini embeddings (`QualitativeAnalysisTool`).
3. Optionally **pulls a live stock price snapshot** (`MarketDataTool`, bonus).
4. **Synthesizes everything with an LLM** into one strict JSON object
   (`ForecastResponse`), validated with Pydantic.
5. **Logs every request/response** (success or failure) to PostgreSQL,
   including timing and error details.

### Agent & tool chaining

```
POST /api/v1/forecast  { "task": "...", "n_quarters": 3 }
        │
        ▼
ForecastService (app/services/forecast_service.py)
  - creates a ForecastLog row (status=pending)
  - times the call
        │
        ▼
run_forecast_agent()  (app/agents/forecast_agent.py)
        │
        ├──► FinancialDataExtractorTool  → financial_metrics_json
        ├──► QualitativeAnalysisTool     → qualitative_json   (RAG / ChromaDB)
        └──► MarketDataTool (optional)   → market_data_json
        │
        ▼
Master reasoning prompt (FORECAST_PROMPT) → gemini-2.5-flash
        │
        ├─ valid JSON?  → done
        └─ invalid JSON → repair pass (FORECAST_REPAIR_PROMPT) → gemini-2.5-flash
        │
        ▼
Pydantic validation (ForecastResponse)
        │
        ▼
ForecastLog row updated (status=success/error, forecast_json, duration_ms)
        │
        ▼
JSON response to caller
```

**Master prompt** design principles (see `app/prompts/forecast_prompt.py`):
- Explicitly documents the three JSON inputs the model will receive
  (financial metrics, qualitative insights, optional market data).
- Locks the output schema down to an exact set of top-level keys.
- Restricts enum fields (`direction`, `severity`, `confidence`) to fixed
  literal values, enforced again by Pydantic on the way out.
- Explicitly forbids hallucinating numbers not present in the tool outputs.
- Forbids markdown fences around the JSON.

---

## 2. Tool & Agent Design

| Tool | File | Responsibility |
|---|---|---|
| `FinancialDataExtractorTool` | `app/tools/financial_extractor.py` | Loads the latest N PDFs from `data/reports`, sends raw text to `gemini-2.5-flash` with a strict extraction prompt, returns a JSON array of per-quarter metrics (revenue, net profit, operating margin, YoY/QoQ growth). |
| `QualitativeAnalysisTool` | `app/tools/qualitative_analysis.py` | Loads transcripts from `data/transcripts`, chunks them (1500 chars / 150 overlap), embeds with `models/gemini-embedding-001`, persists in **ChromaDB**, retrieves top-8 relevant chunks, and synthesizes themes/sentiment/risks/opportunities via `gemini-2.5-flash`. |
| `MarketDataTool` (bonus, optional) | `app/tools/market_data.py` | Fetches TCS's live stock price via `yfinance`. Non-fatal on failure — the forecast still proceeds. Toggle with `ENABLE_MARKET_DATA_TOOL`. |
| Forecast Agent | `app/agents/forecast_agent.py` | Orchestrates the three tools above, builds the master prompt, calls `gemini-2.5-flash` for reasoning, and runs a one-shot JSON repair pass if the first response isn't valid JSON. |

Guardrails implemented:
- Strict Pydantic schemas on both the API request and the final response —
  invalid agent output is caught and surfaced as a `502`/`500` with a clear
  message, never silently passed through.
- No hallucinated numeric values (enforced via prompt instructions).
- Enum-restricted fields (`up/down/flat`, `low/medium/high`).
- JSON repair pass before giving up.
- Every request/response/error is persisted to PostgreSQL for auditability.
- Centralized, typed exception hierarchy (`app/core/exceptions.py`) mapped to
  meaningful HTTP status codes (404 for missing data, 422 for extraction
  failures, 502 for LLM/JSON failures, 500 for anything unexpected).

---

## 3. Project Structure

```
tcs-forecast-agent/
├── app/
│   ├── main.py                    # FastAPI app, lifespan, CORS, exception handlers
│   ├── core/
│   │   ├── config.py              # Pydantic Settings (.env driven)
│   │   ├── logging_config.py      # Console + rotating file logging
│   │   └── exceptions.py          # Custom exceptions + FastAPI handlers
│   ├── db/
│   │   ├── base.py                # SQLAlchemy declarative Base
│   │   ├── session.py             # Engine, SessionLocal, get_db, init_db
│   │   └── models.py              # ForecastLog ORM model (JSONB)
│   ├── schemas/
│   │   └── forecast.py            # Pydantic request/response models
│   ├── prompts/
│   │   ├── metrics_prompt.py      # FinancialDataExtractorTool prompt
│   │   ├── qualitative_prompt.py  # QualitativeAnalysisTool prompt
│   │   └── forecast_prompt.py     # Master reasoning + repair prompts
│   ├── tools/
│   │   ├── financial_extractor.py
│   │   ├── qualitative_analysis.py
│   │   └── market_data.py
│   ├── agents/
│   │   └── forecast_agent.py      # Orchestration logic
│   ├── services/
│   │   └── forecast_service.py    # DB logging + timing around the agent
│   ├── api/
│   │   ├── deps.py
│   │   └── v1/
│   │       ├── router.py
│   │       └── endpoints/
│   │           ├── forecast.py    # POST /forecast, GET /forecast/logs...
│   │           └── health.py      # GET /health
│   └── utils/
│       └── json_utils.py          # Shared JSON repair/extraction helpers
├── data/
│   ├── reports/                   # Put quarterly report PDFs here
│   ├── transcripts/                # Put earnings call transcript PDFs/TXTs here
│   └── vectorstore/                # Auto-generated ChromaDB persistence
├── scripts/
│   └── init_postgres.sql          # Optional CREATE DATABASE script
├── tests/
│   └── test_health.py
├── logs/                          # Rotating app.log written here at runtime
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 4. Setup Instructions

### 4.1 Prerequisites
- Python 3.11+
- PostgreSQL 14+ (running locally, in Docker, or a managed instance)
- A Google Gemini API key (from [Google AI Studio](https://aistudio.google.com/apikey))

### 4.2 Clone & create a virtual environment

```bash
git clone <your-repo-url> tcs-forecast-agent
cd tcs-forecast-agent

python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 4.3 Install dependencies

```bash
pip install -r requirements.txt
```

### 4.4 Set up PostgreSQL

**Option A — local PostgreSQL install:**

```bash
psql -U postgres -f scripts/init_postgres.sql
```

This creates the `tcs_forecast_agent` database. Application tables
(`forecast_logs`) are created automatically on startup — no manual `CREATE
TABLE` needed.

**Option B — Docker:**

```bash
docker run --name tcs-postgres -e POSTGRES_PASSWORD=postgres \
  -e POSTGRES_DB=tcs_forecast_agent -p 5432:5432 -d postgres:16-alpine
```

**Option C — full stack via docker-compose** (see §7).

### 4.5 Configure environment variables

```bash
cp .env.example .env
```

Edit `.env`:

```dotenv
GOOGLE_API_KEY=your-google-gemini-api-key-here
POSTGRES_USER=postgres
POSTGRES_PASSWORD=postgres
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=tcs_forecast_agent
```

All available variables (and their defaults) are documented in
`.env.example` — this includes model names, RAG chunking parameters, log
level, and the optional `MarketDataTool` toggle.

### 4.6 Add source documents

Download at least **3 quarterly financial reports** and **2–3 earnings call
transcripts** for TCS from
[screener.in/company/TCS/consolidated/#documents](https://www.screener.in/company/TCS/consolidated/#documents)
(or the official
[tcs.com investor relations](https://www.tcs.com/investor-relations) page),
and place them as:

```
data/reports/TCS_Q1_FY26_results.pdf
data/reports/TCS_Q2_FY26_results.pdf
data/reports/TCS_Q3_FY26_results.pdf

data/transcripts/tcs_q1_fy26_transcript.pdf
data/transcripts/tcs_q2_fy26_transcript.pdf
data/transcripts/tcs_q3_fy26_transcript.pdf
```

> Filenames should sort so the most recent quarter sorts last alphabetically
> (e.g. include the fiscal year/quarter in the name) — the tool picks the
> latest N files by filename.

---

## 5. How to Run

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

On startup the app will:
- Configure logging (console + `logs/app.log`, rotating at 10 MB × 5 backups)
- Create the `forecast_logs` table in PostgreSQL if it doesn't exist

Open:
- **Swagger UI:** http://127.0.0.1:8000/docs
- **ReDoc:** http://127.0.0.1:8000/redoc
- **Health check:** http://127.0.0.1:8000/api/v1/health

---

## 6. API Testing

### 6.1 Swagger UI

1. Go to `http://127.0.0.1:8000/docs`.
2. Expand `POST /api/v1/forecast`, click **Try it out**.
3. Use the sample request body below, then **Execute**.

### 6.2 Postman / curl

**Sample request:**

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/forecast" \
  -H "Content-Type: application/json" \
  -d '{
        "task": "Analyze the financial reports and transcripts for the last three quarters and provide a qualitative forecast for the upcoming quarter. Identify key financial trends, summarize managements stated outlook, and highlight any significant risks or opportunities mentioned.",
        "n_quarters": 3
      }'
```

**Sample response:**

```json
{
  "company": "TCS",
  "horizon": "next quarter",
  "financial_trends": [
    {
      "name": "Revenue growth",
      "direction": "up",
      "explanation": "Consolidated revenue grew QoQ across the last three quarters, driven by continued deal wins in BFSI and cloud modernization."
    },
    {
      "name": "Operating margin",
      "direction": "flat",
      "explanation": "Operating margin stayed within a narrow band of 24-25% over the analyzed quarters, indicating stable cost discipline."
    }
  ],
  "management_outlook_summary": "Management struck a cautiously optimistic tone, citing a healthy large-deal pipeline in North America and Europe while flagging near-term demand softness in discretionary spend.",
  "key_risks": [
    {
      "description": "Macro uncertainty in BFSI clients slowing decision cycles.",
      "severity": "medium"
    }
  ],
  "key_opportunities": [
    {
      "description": "Large deal pipeline in cloud and AI-led transformation engagements.",
      "confidence": "medium"
    }
  ],
  "reasoning": "Revenue and margin trends across the last three quarters were combined with management's forward-looking commentary from the earnings calls to derive a moderately positive but cautious outlook for the next quarter, without introducing any figures not present in the source data.",
  "market_data": {
    "ticker": "TCS.NS",
    "current_price": 4123.55,
    "currency": "INR",
    "as_of": "2026-07-02T10:15:00+00:00",
    "note": null
  }
}
```

> The exact numbers/wording will vary run to run since this is LLM-generated,
> grounded output — the **shape** of the JSON is guaranteed by Pydantic
> validation.

**Other endpoints:**

```bash
# List recent forecast requests
curl "http://127.0.0.1:8000/api/v1/forecast/logs?limit=10"

# Fetch a single logged request
curl "http://127.0.0.1:8000/api/v1/forecast/logs/<uuid>"

# Health check
curl "http://127.0.0.1:8000/api/v1/health"
```

**Postman:** import the OpenAPI schema directly — Postman → *Import* → paste
`http://127.0.0.1:8000/openapi.json` — to auto-generate a full collection
with example bodies.

### 6.3 Running automated tests

```bash
pytest -v
```

---

## 7. Running with Docker (optional)

```bash
cp .env.example .env   # fill in GOOGLE_API_KEY
docker compose up --build
```

This starts PostgreSQL and the API together; the API will be available at
`http://localhost:8000/docs`. Place report/transcript PDFs into the local
`data/` folder — it's bind-mounted into the container.

---

## 8. AI Stack & Reasoning Approach

- **Models used:** `gemini-2.5-flash` (master reasoning/synthesis and
  deterministic extraction — metrics parsing & qualitative synthesis),
  `models/gemini-embedding-001` (transcript embeddings).
- **Techniques:** tool-based agent orchestration (LangChain `@tool`
  decorators invoked directly from the orchestrator — a deterministic,
  auditable chain rather than a free-roaming agent executor, which matters
  for reproducibility of financial output), RAG over ChromaDB, strict
  JSON-schema prompting, and a secondary JSON-repair LLM pass as a guardrail.
- **What the AI achieves end-to-end:** retrieves and reads the latest N
  quarterly PDFs, extracts normalized metrics per quarter, retrieves the
  most semantically relevant transcript excerpts, synthesizes qualitative
  themes/sentiment/risks/opportunities, and finally fuses both into one
  forward-looking structured forecast — with every step logged and every
  final output schema-validated before it reaches the caller.
- **Guardrails & evaluation:** enum-restricted output fields, an explicit
  "do not hallucinate numbers" instruction grounded in the actual tool
  outputs, a JSON-repair retry, and end-to-end Pydantic validation that
  rejects malformed agent output before it's persisted or returned.
- **Limits & tradeoffs:**

  | Tradeoff | Reason | Mitigation |
  |---|---|---|
  | PDF parsing depends on text quality | Some PDFs are scanned images | Could add OCR (e.g. `pytesseract`) as a fallback loader |
  | Embedding/LLM costs scale with transcript size | RAG needs enough chunks for good retrieval | Tunable chunk size/overlap/top-k in `.env` |
  | LLM may still occasionally emit malformed JSON | Natural model variance | One repair pass; further retries could be added |
  | `create_all` is used instead of migrations | Simpler for local/dev setup | Alembic is already a dependency — a `alembic init` + first migration is a natural next step for production |
