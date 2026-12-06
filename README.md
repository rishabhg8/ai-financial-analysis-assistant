# AI Financial Analysis Assistant

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/backend-FastAPI-009688)
![Streamlit](https://img.shields.io/badge/frontend-Streamlit-ff4b4b)
![License](https://img.shields.io/badge/license-MIT-green)

A small full-stack GenAI app for financial research. It has three tools behind a Streamlit UI and a FastAPI backend:

| Tool | What it does |
|---|---|
| **Research Agent** | Searches the web (DuckDuckGo) and writes a structured, sourced markdown report. |
| **Stock Agent** | Pulls live prices, returns, valuation ratios and news, then compares companies side by side. |
| **Report Q&A (RAG)** | Upload an annual report PDF and ask questions. Answers cite page numbers. |

It also ships a small **MCP server** that exposes the market-data tools to MCP clients such as Claude Desktop or Cursor.

> Educational project. Nothing here is investment advice.

## Demo

Report Q&A on Eternal's FY2025-26 annual report (409 pages, 1,366 chunks). The answer cites the pages it came from, and the UI shows which provider and model answered.

![Report Q&A tab answering "what is the gross revenue for fy2026" with page citations](docs/images/rag-report-qa-demo.png)

## Architecture

```mermaid
flowchart LR
  UI["Streamlit UI"] -->|HTTP| API["FastAPI backend"]
  API --> G["Guardrails<br/>input checks, secret redaction, rate limit"]
  API --> R["Provider router<br/>with automatic failover"]
  R --> A["Agno agents<br/>research, stock"]
  R --> RAG["PDF RAG<br/>pypdf, FastEmbed, FAISS"]
  A --> M["Market data<br/>Yahoo Finance, yfinance"]
  A --> W["DuckDuckGo search"]
  MCP["MCP server"] --> M
  R --> L["LLMs: Groq, OpenRouter,<br/>Gemini, OpenAI"]
```

Highlights:

- **Multi-provider LLM routing.** In `auto` mode each tool prefers a different provider and fails over to the next on rate limits, timeouts or quota errors.
- **Local RAG.** Page-aware chunking, local embeddings (`BAAI/bge-small-en-v1.5`), and a FAISS index cached on disk, so a re-uploaded PDF is not re-embedded.
- **Guardrails.** Prompt-injection and off-topic checks, PDF validation, API-key redaction in outputs and errors, and a per-IP rate limit. These are heuristic safeguards, not a security guarantee.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/rishabhg8/ai-financial-analysis-assistant.git
cd ai-financial-analysis-assistant
uv sync
cp .env.example .env     # Windows PowerShell: Copy-Item .env.example .env
```

Add at least one LLM key to `.env`. Groq, Gemini and OpenRouter all have free tiers.

Run the backend and the UI in two terminals:

```bash
uv run uvicorn backend.main:app --port 8000      # API docs at http://127.0.0.1:8000/docs
uv run streamlit run frontend/app.py             # UI at http://localhost:8501
```

You can also paste a key into the UI sidebar instead of using `.env`. It is sent only as a request header and is not stored.

The first PDF upload downloads the embedding model, so it takes longer.

## Configuration

Settings come from `.env`, then from `.streamlit/secrets.toml`. See [`.env.example`](.env.example) for all options.

| Variable | Purpose | Default |
|---|---|---|
| `GROQ_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY` | Provider keys (at least one needed) | empty |
| `*_MODEL` (e.g. `GROQ_MODEL`) | Default model per provider | see `.env.example` |
| `LLM_PROVIDER` | `auto`, `groq`, `gemini`, `openrouter` or `openai` | `auto` |
| `EMBEDDING_MODEL` | FastEmbed model for RAG | `BAAI/bge-small-en-v1.5` |
| `BACKEND_URL` | Backend address used by the UI | `http://127.0.0.1:8000` |

In `auto` mode the provider order is:

- Stocks and Report Q&A: Groq, Gemini, OpenRouter, OpenAI
- Research: OpenRouter, Groq, Gemini, OpenAI

Only providers with a configured key are used.

## API

Interactive docs are at `/docs` when the backend is running.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Status, provider and routing info |
| GET | `/api/market/quote/{ticker}` | Live quote and fundamentals (no LLM tokens) |
| GET | `/api/market/search?q=` | Company name to ticker |
| POST | `/api/research` | Research agent |
| POST | `/api/stocks` | Stock analysis agent |
| POST | `/api/rag/upload` | Upload and index a PDF |
| POST | `/api/rag/ask` | Ask a question about an indexed PDF |
| DELETE | `/api/rag/cache` | Clear cached indexes |

```bash
curl -X POST http://127.0.0.1:8000/api/stocks \
  -H "Content-Type: application/json" \
  -d '{"query": "Compare TCS.NS and INFY.NS on valuation and growth"}'
```

## MCP server

Exposes `stock_snapshot`, `stock_compare` and `ticker_search` over stdio. It needs no API key.

```bash
uv run python -m backend.mcp_server
```

## Testing

`tests/e2e_smoke.py` is an end-to-end smoke test. It starts the backend, checks the guardrails and market data, then calls the live LLM endpoints. It therefore needs API keys, network access, and an annual report PDF named `Eternal_Annual_Report_2025-26.pdf` in the project root. The PDF is not in the repo.

```bash
uv run python tests/e2e_smoke.py
```

## Project layout

```
backend/
  main.py          FastAPI app, routes, provider routing
  config.py        Settings, provider specs, failover chain
  security.py      Guardrails, redaction, rate limiter
  errors.py        Quota detection and provider cooldowns
  schemas.py       Pydantic request/response models
  mcp_server.py    MCP market-data server
  services/
    agents.py      Agno research and stock agents
    market_data.py Yahoo Finance + yfinance, cached
    rag.py         PDF chunking, embeddings, FAISS store
frontend/app.py    Streamlit UI
docs/images/       README screenshots
tests/             End-to-end smoke test
```

## Known limitations

- Scanned PDFs without a text layer are not supported (no OCR).
- Market data comes from unofficial Yahoo Finance endpoints and may be delayed or break.
- The rate limiter and provider cooldowns are in memory, so they reset on restart and are not shared across workers.
- CORS allows all origins, which is fine for local use but not for a public deployment.

## Roadmap

- [ ] Offline unit tests and CI
- [ ] Portfolio analysis
- [ ] Docker setup

## License

MIT. See [LICENSE](LICENSE).
