from dataclasses import asdict

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
import httpx
from openai import APITimeoutError, RateLimitError

from backend.config import (
    MODULE_PROVIDER_PRIORITY,
    PROVIDERS,
    ModelAttempt,
    ModuleName,
    ProviderChoice,
    ProviderName,
    Settings,
    build_candidate_models,
    get_settings,
)
from backend.errors import DailyQuotaExceededError
from backend.schemas import (
    AgentRequest,
    AgentResponse,
    HealthResponse,
    ProviderInfoSchema,
    RagAskRequest,
    RagAskResponse,
    SourceExcerptSchema,
    UploadResponse,
)
from backend.security import (
    GuardrailViolation,
    RateLimiter,
    redact_secrets,
    validate_pdf_upload,
    validate_user_input,
)
from backend.services.agents import run_agent
from backend.services.market_data import get_stock_snapshot_dict, search_tickers_list
from backend.services.rag import DocumentStore

settings = get_settings()
document_store = DocumentStore(embedding_model=settings.embedding_model)
rate_limiter = RateLimiter(max_requests=30, window_seconds=60)

app = FastAPI(
    title="AI Financial Analysis Assistant API",
    version="0.3.0",
    description="FastAPI backend for financial research, stock analysis, market quotes, and PDF annual report RAG.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


def enforce_rate_limit(request: Request) -> None:
    client_ip = request.client.host if request.client else "unknown"
    if not rate_limiter.check(client_ip):
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please wait a moment before sending more requests.",
        )


def build_execution_plan(
    module: ModuleName,
    provider_req: ProviderChoice | None,
    model_req: str | None,
    x_api_key: str | None,
    x_openrouter_api_key: str | None,
    cfg: Settings,
) -> list[ModelAttempt]:
    """Build an ordered list of (provider, model, api_key, base_url) attempts.

    In 'auto' mode, spreads load across modules (RAG/Stocks -> Groq, Research -> OpenRouter)
    and automatically fails over across all configured providers on quota/rate-limit errors.
    """
    choice: ProviderChoice = provider_req or cfg.resolve_default_provider()
    header_key = (x_api_key or "").strip()

    if choice == "auto":
        attempts: list[ModelAttempt] = []
        for provider in MODULE_PROVIDER_PRIORITY[module]:
            api_key = cfg.api_key_for(provider)
            if not api_key and provider == "openrouter" and (x_openrouter_api_key or "").strip():
                api_key = (x_openrouter_api_key or "").strip()
            if not api_key:
                continue
            default_model = cfg.default_model_for(provider)
            for m in build_candidate_models(provider, default_model, max_candidates=2):
                attempts.append(
                    ModelAttempt(
                        provider=provider,
                        model_id=m,
                        api_key=api_key,
                        base_url=cfg.base_url_for(provider),
                    )
                )
        if not attempts:
            raise HTTPException(
                status_code=400,
                detail=(
                    "No LLM API keys are configured on the backend. "
                    "Add GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY, or OPENAI_API_KEY in "
                    ".env / .streamlit/secrets.toml, or choose a provider and paste a key in the sidebar."
                ),
            )
        return attempts

    provider: ProviderName = choice
    api_key = header_key
    if not api_key and provider == "openrouter":
        api_key = (x_openrouter_api_key or "").strip()
    api_key = api_key or cfg.api_key_for(provider)

    if not api_key:
        spec = PROVIDERS[provider]
        raise HTTPException(
            status_code=400,
            detail=(
                f"{spec.label} API key is required. Paste it in the sidebar or configure "
                f"{provider.upper()}_API_KEY in .env / .streamlit/secrets.toml (get a key at {spec.key_url})."
            ),
        )

    model_id = (model_req or "").strip() or cfg.default_model_for(provider)
    base_url = cfg.base_url_for(provider)
    return [
        ModelAttempt(provider=provider, model_id=m, api_key=api_key, base_url=base_url)
        for m in build_candidate_models(provider, model_id, max_candidates=3)
    ]


@app.get("/health", response_model=HealthResponse)
def health(cfg: Settings = Depends(get_settings)) -> HealthResponse:
    default_provider = cfg.resolve_default_provider()
    providers_info: dict[ProviderName, ProviderInfoSchema] = {}
    for name, spec in PROVIDERS.items():
        default_model = cfg.default_model_for(name)
        models = list(dict.fromkeys([default_model, *spec.models]))
        providers_info[name] = ProviderInfoSchema(
            label=spec.label,
            has_key=bool(cfg.api_key_for(name)),
            default_model=default_model,
            models=models,
            key_url=spec.key_url,
        )

    module_routing: dict[ModuleName, str] = {}
    for mod in ("research", "stocks", "rag"):
        pref = cfg.preferred_provider_for_module(mod)  # type: ignore[arg-type]
        module_routing[mod] = f"{pref} ({cfg.default_model_for(pref)})"  # type: ignore[index]

    primary = cfg.preferred_provider_for_module("stocks")
    return HealthResponse(
        status="ok",
        default_provider=default_provider,
        model=cfg.default_model_for(primary),
        has_default_api_key=bool(cfg.configured_providers()),
        module_routing=module_routing,
        providers=providers_info,
    )


@app.get("/api/market/quote/{ticker}", dependencies=[Depends(enforce_rate_limit)])
async def market_quote(ticker: str) -> dict:
    clean = ticker.strip().upper()
    if not clean or len(clean) > 20:
        raise HTTPException(status_code=400, detail="Invalid ticker symbol.")
    data = await run_in_threadpool(get_stock_snapshot_dict, clean)
    if "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return data


@app.get("/api/market/search", dependencies=[Depends(enforce_rate_limit)])
async def market_search(q: str = Query(..., min_length=1, max_length=80)) -> dict:
    results = await run_in_threadpool(search_tickers_list, q, 6)
    return {"query": q, "results": results}


@app.post("/api/research", response_model=AgentResponse, dependencies=[Depends(enforce_rate_limit)])
def research(
    req: AgentRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_openrouter_api_key: str | None = Header(default=None, alias="X-OpenRouter-API-Key"),
    cfg: Settings = Depends(get_settings),
) -> AgentResponse:
    try:
        clean_query = validate_user_input(req.query, require_financial_domain=True)
    except GuardrailViolation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    attempts = build_execution_plan("research", req.provider, req.model, x_api_key, x_openrouter_api_key, cfg)
    all_secrets = [a.api_key for a in attempts] + cfg.all_configured_secrets()

    try:
        result, provider_used, model_used = run_agent(
            "research",
            clean_query,
            attempts=attempts,
            extra_secrets=all_secrets,
        )
        return AgentResponse(result=result, provider=provider_used, model=model_used)
    except DailyQuotaExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (APITimeoutError, httpx.TimeoutException) as exc:
        raise HTTPException(
            status_code=504,
            detail="Upstream LLM provider timed out. Please retry or switch Provider in Settings.",
        ) from exc
    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="Upstream rate limit reached. Please retry shortly or switch Provider in Settings.",
        ) from exc
    except Exception as exc:
        safe_err = redact_secrets(str(exc), extra_secrets=all_secrets)
        status_code = 429 if "429" in safe_err or "rate limit" in safe_err.lower() else 502
        raise HTTPException(status_code=status_code, detail=f"Research agent failed: {safe_err}") from exc


@app.post("/api/stocks", response_model=AgentResponse, dependencies=[Depends(enforce_rate_limit)])
def stocks(
    req: AgentRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_openrouter_api_key: str | None = Header(default=None, alias="X-OpenRouter-API-Key"),
    cfg: Settings = Depends(get_settings),
) -> AgentResponse:
    try:
        clean_query = validate_user_input(req.query, require_financial_domain=True)
    except GuardrailViolation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    attempts = build_execution_plan("stocks", req.provider, req.model, x_api_key, x_openrouter_api_key, cfg)
    all_secrets = [a.api_key for a in attempts] + cfg.all_configured_secrets()

    try:
        result, provider_used, model_used = run_agent(
            "stock",
            clean_query,
            attempts=attempts,
            extra_secrets=all_secrets,
        )
        return AgentResponse(result=result, provider=provider_used, model=model_used)
    except DailyQuotaExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (APITimeoutError, httpx.TimeoutException) as exc:
        raise HTTPException(
            status_code=504,
            detail="Upstream LLM provider timed out. Please retry or switch Provider in Settings.",
        ) from exc
    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="Upstream rate limit reached. Please retry shortly or switch Provider in Settings.",
        ) from exc
    except Exception as exc:
        safe_err = redact_secrets(str(exc), extra_secrets=all_secrets)
        status_code = 429 if "429" in safe_err or "rate limit" in safe_err.lower() else 502
        raise HTTPException(status_code=status_code, detail=f"Stock agent failed: {safe_err}") from exc


@app.delete("/api/rag/cache", dependencies=[Depends(enforce_rate_limit)])
def clear_rag_cache() -> dict:
    removed = document_store.clear_cache()
    return {"status": "cleared", "disk_entries_removed": removed}


@app.post("/api/rag/upload", response_model=UploadResponse, dependencies=[Depends(enforce_rate_limit)])
async def upload_pdf(
    file: UploadFile = File(...),
    force_reindex: bool = Query(default=False, description="Bypass cache and re-chunk/re-embed live"),
) -> UploadResponse:
    filename = file.filename or "report.pdf"
    pdf_bytes = await file.read()
    try:
        validate_pdf_upload(filename, pdf_bytes)
    except GuardrailViolation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        doc, from_cache = await run_in_threadpool(
            lambda: document_store.index_pdf(pdf_bytes, filename, force_reindex=force_reindex)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        safe_err = redact_secrets(str(exc))
        raise HTTPException(status_code=500, detail=f"Failed to index PDF: {safe_err}") from exc

    return UploadResponse(
        doc_id=doc.doc_id,
        filename=doc.filename,
        num_pages=doc.num_pages,
        num_chunks=len(doc.chunks),
        cached=from_cache,
    )


@app.post("/api/rag/ask", response_model=RagAskResponse, dependencies=[Depends(enforce_rate_limit)])
def ask_rag(
    req: RagAskRequest,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    x_openrouter_api_key: str | None = Header(default=None, alias="X-OpenRouter-API-Key"),
    cfg: Settings = Depends(get_settings),
) -> RagAskResponse:
    try:
        clean_question = validate_user_input(req.question, require_financial_domain=False)
    except GuardrailViolation as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    attempts = build_execution_plan("rag", req.provider, req.model, x_api_key, x_openrouter_api_key, cfg)
    all_secrets = [a.api_key for a in attempts] + cfg.all_configured_secrets()

    try:
        answer, sources, provider_used, model_used = document_store.answer_question(
            doc_id=req.doc_id,
            question=clean_question,
            attempts=attempts,
            top_k=req.top_k,
            extra_secrets=all_secrets,
        )
        return RagAskResponse(
            answer=answer,
            doc_id=req.doc_id,
            chunks_used=len(sources),
            provider=provider_used,
            model_used=model_used,
            sources=[SourceExcerptSchema(**asdict(s)) for s in sources],
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except DailyQuotaExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except (APITimeoutError, httpx.TimeoutException) as exc:
        raise HTTPException(
            status_code=504,
            detail="Upstream LLM provider timed out. Please retry or switch Provider in Settings.",
        ) from exc
    except RateLimitError as exc:
        raise HTTPException(
            status_code=429,
            detail="Upstream rate limit reached. Please retry shortly or switch Provider in Settings.",
        ) from exc
    except Exception as exc:
        safe_err = redact_secrets(str(exc), extra_secrets=all_secrets)
        status_code = 429 if "429" in safe_err or "rate limit" in safe_err.lower() else 502
        raise HTTPException(status_code=status_code, detail=f"RAG query failed: {safe_err}") from exc
