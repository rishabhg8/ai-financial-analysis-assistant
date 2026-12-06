import os

import httpx
import streamlit as st

st.set_page_config(page_title="AI Financial Analysis Assistant", page_icon="📈", layout="wide")


def get_config(name: str, default: str = "") -> str:
    try:
        return str(st.secrets[name])
    except Exception:
        return os.getenv(name, default)


DEFAULT_BACKEND_URL = get_config("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")


def extract_error(response: httpx.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except Exception:
        pass
    return f"HTTP {response.status_code}: {response.text}"


def show_api_error(response: httpx.Response) -> None:
    msg = extract_error(response)
    if response.status_code in (400, 429, 504):
        st.warning(msg)
    else:
        st.error(msg)


def check_health(backend_url: str) -> dict | None:
    try:
        resp = httpx.get(f"{backend_url}/health", timeout=3.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


# ---------------- Sidebar ----------------
st.sidebar.title("Settings")
backend_url = st.sidebar.text_input("FastAPI Backend URL", value=DEFAULT_BACKEND_URL).rstrip("/")

health = check_health(backend_url)
if health is None:
    st.sidebar.error("Backend: Disconnected")
else:
    st.sidebar.success("Backend: Connected")

st.title("📈 AI Financial Analysis Assistant")
st.caption("Research agent · Stock agent · Live quotes · Annual-report RAG (FastAPI + Streamlit + MCP)")

if health is None:
    st.error(
        f"Cannot reach FastAPI backend at `{backend_url}`. "
        "Start it in a terminal with:\n\n"
        "```bash\nuv run uvicorn backend.main:app --reload\n```"
    )
    st.stop()

providers_map: dict = health.get("providers") or {}
provider_options = ["auto"] + (list(providers_map.keys()) or ["groq", "openrouter", "gemini", "openai"])
default_provider = health.get("default_provider", "auto")
default_idx = provider_options.index(default_provider) if default_provider in provider_options else 0


def _provider_label(p: str) -> str:
    if p == "auto":
        return "Auto (Smart Per-Module + Failover)"
    return providers_map.get(p, {}).get("label", p)


selected_provider = st.sidebar.selectbox(
    "LLM Provider",
    options=provider_options,
    index=default_idx,
    format_func=_provider_label,
)

selected_model: str | None = None
user_key = ""

if selected_provider == "auto":
    routing = health.get("module_routing") or {}
    st.sidebar.caption(
        "**Smart Module Routing (with auto-failover):**\n"
        f"- Research: `{routing.get('research', 'auto')}`\n"
        f"- Stocks: `{routing.get('stocks', 'auto')}`\n"
        f"- Report RAG: `{routing.get('rag', 'auto')}`"
    )
    has_key = bool(health.get("has_default_api_key"))
    if not has_key:
        st.info("No backend LLM keys detected. Select a provider in the sidebar and paste an API key to start.")
        st.stop()
else:
    provider_info = providers_map.get(selected_provider, {})
    model_options = list(provider_info.get("models") or [provider_info.get("default_model", "")]) + ["Custom..."]
    model_choice = st.sidebar.selectbox(
        "Model",
        options=model_options,
        index=0,
        key=f"model_select_{selected_provider}",
    )
    if model_choice == "Custom...":
        selected_model = (
            st.sidebar.text_input(
                "Custom Model ID",
                value=provider_info.get("default_model", ""),
                key=f"custom_model_{selected_provider}",
            ).strip()
            or provider_info.get("default_model", "")
        )
    else:
        selected_model = model_choice

    key_url = provider_info.get("key_url", "")
    user_key = st.sidebar.text_input(
        f"{provider_info.get('label', selected_provider)} API key"
        + (" (optional)" if provider_info.get("has_key") else " (required)"),
        type="password",
        key=f"api_key_{selected_provider}",
        help=f"Get a key at {key_url}. Leave empty if already configured on the backend.",
    )
    st.sidebar.caption(f"Active: `{selected_provider}` · `{selected_model}`")

    has_key = bool(user_key.strip()) or bool(provider_info.get("has_key"))
    if not has_key:
        st.info(
            f"Add your **{provider_info.get('label', selected_provider)}** API key in the sidebar "
            f"(get one at {key_url}), or switch Provider to **Auto**."
        )
        st.stop()

st.sidebar.divider()
st.sidebar.caption("🛡️ Security Guardrails Active: Financial queries only; prompt-injection & secret protection enabled.")


def auth_headers() -> dict[str, str]:
    return {"X-API-Key": user_key.strip()} if user_key.strip() else {}


def llm_payload(**extra) -> dict:
    payload = {"provider": selected_provider, **extra}
    if selected_model:
        payload["model"] = selected_model
    return payload


# ---------------- UI ----------------
tab1, tab2, tab3 = st.tabs(["🔎 Research Agent", "💹 Stock Agent", "📄 Report Q&A (RAG)"])

with tab1:
    rq = st.text_area("Research topic", "Applications of Gen AI in Financial Services", key="rq")
    if st.button("Run research", key="rb"):
        with st.spinner("Researching..."):
            try:
                resp = httpx.post(
                    f"{backend_url}/api/research",
                    json=llm_payload(query=rq),
                    headers=auth_headers(),
                    timeout=180.0,
                )
                if resp.is_success:
                    st.session_state["research_response"] = resp.json()
                else:
                    show_api_error(resp)
            except Exception as exc:
                st.error(f"Request failed: {exc}")

    research_resp = st.session_state.get("research_response")
    if research_resp:
        st.markdown(research_resp["result"])
        if research_resp.get("model"):
            st.caption(f"Answered by `{research_resp.get('provider', selected_provider)}` · `{research_resp['model']}`")

with tab2:
    with st.expander("⚡ Quick Free Live Quote (Zero LLM Tokens)", expanded=False):
        qcol1, qcol2 = st.columns([3, 1])
        ticker_input = qcol1.text_input("Ticker symbol (e.g. TCS.NS, ETERNAL.NS, AAPL)", value="TCS.NS", key="qt")
        if qcol2.button("Get quote", key="qb", use_container_width=True) and ticker_input.strip():
            with st.spinner("Fetching live market data..."):
                try:
                    qresp = httpx.get(f"{backend_url}/api/market/quote/{ticker_input.strip()}", timeout=20.0)
                    if qresp.is_success:
                        st.session_state["quick_quote"] = qresp.json()
                    else:
                        show_api_error(qresp)
                except Exception as exc:
                    st.error(f"Quote lookup failed: {exc}")

        qq = st.session_state.get("quick_quote")
        if qq:
            m1, m2, m3, m4 = st.columns(4)
            cur = qq.get("currency") or ""
            m1.metric(f"{qq.get('ticker')} Price", f"{cur} {qq.get('price', 'N/A')}")
            m2.metric("Market Cap", qq.get("market_cap") or "N/A")
            m3.metric("P/E (TTM)", qq.get("pe_trailing") or "N/A")
            m4.metric("1Y Return", qq.get("return_1y") or "N/A")
            st.caption(
                f"{qq.get('name', '')} · 52W Range: {qq.get('52w_low')} – {qq.get('52w_high')} "
                f"· Sources: {', '.join(qq.get('data_sources', []))}"
            )

    sq = st.text_area(
        "Stock query",
        "Compare TCS.NS, INFY.NS and DIXON.NS: market position, growth and AI outlook",
        key="sq",
    )
    if st.button("Analyze stocks", key="sb"):
        with st.spinner("Analyzing..."):
            try:
                resp = httpx.post(
                    f"{backend_url}/api/stocks",
                    json=llm_payload(query=sq),
                    headers=auth_headers(),
                    timeout=180.0,
                )
                if resp.is_success:
                    st.session_state["stock_response"] = resp.json()
                else:
                    show_api_error(resp)
            except Exception as exc:
                st.error(f"Request failed: {exc}")

    stock_resp = st.session_state.get("stock_response")
    if stock_resp:
        st.markdown(stock_resp["result"])
        if stock_resp.get("model"):
            st.caption(f"Answered by `{stock_resp.get('provider', selected_provider)}` · `{stock_resp['model']}`")

with tab3:
    rcol1, rcol2 = st.columns([4, 1])
    force_reindex = rcol1.checkbox("Force fresh chunking & re-indexing (bypass cache)", value=False, key="force_re")
    if rcol2.button("Clear RAG cache", key="clear_rag_btn", use_container_width=True):
        try:
            cresp = httpx.delete(f"{backend_url}/api/rag/cache", timeout=10.0)
            if cresp.is_success:
                for k in ("pdf_sig", "rag_doc", "rag_response"):
                    st.session_state.pop(k, None)
                st.toast("RAG cache cleared (memory + disk).")
            else:
                show_api_error(cresp)
        except Exception as exc:
            st.error(f"Failed to clear cache: {exc}")

    pdf = st.file_uploader("Upload an annual report (PDF)", type="pdf")
    if pdf is not None:
        file_sig = (pdf.name, pdf.size, force_reindex)
        if st.session_state.get("pdf_sig") != file_sig:
            with st.spinner("Uploading and indexing document on backend..."):
                try:
                    resp = httpx.post(
                        f"{backend_url}/api/rag/upload",
                        params={"force_reindex": str(force_reindex).lower()},
                        files={"file": (pdf.name, pdf.getvalue(), "application/pdf")},
                        timeout=300.0,
                    )
                    if resp.is_success:
                        data = resp.json()
                        st.session_state["pdf_sig"] = file_sig
                        st.session_state["rag_doc"] = data
                        st.session_state.pop("rag_response", None)
                    else:
                        show_api_error(resp)
                except Exception as exc:
                    st.error(f"Upload failed: {exc}")

    rag_doc = st.session_state.get("rag_doc")
    if rag_doc:
        cache_note = " · loaded from cache" if rag_doc.get("cached") else ""
        st.success(
            f"Indexed `{rag_doc['filename']}` "
            f"({rag_doc['num_pages']} pages · {rag_doc['num_chunks']} chunks{cache_note})"
        )
        dq = st.text_input("Ask a question about the report", key="dq")
        if st.button("Ask", key="db") and dq.strip():
            with st.spinner("Searching report..."):
                try:
                    resp = httpx.post(
                        f"{backend_url}/api/rag/ask",
                        json=llm_payload(doc_id=rag_doc["doc_id"], question=dq),
                        headers=auth_headers(),
                        timeout=120.0,
                    )
                    if resp.is_success:
                        st.session_state["rag_response"] = resp.json()
                    else:
                        show_api_error(resp)
                except Exception as exc:
                    st.error(f"Request failed: {exc}")

        rag_response = st.session_state.get("rag_response")
        if rag_response:
            st.markdown(rag_response["answer"])
            if rag_response.get("model_used"):
                st.caption(
                    f"Answered by `{rag_response.get('provider', selected_provider)}` · `{rag_response['model_used']}`"
                )
            sources = rag_response.get("sources") or []
            if sources:
                with st.expander(f"Sources & Page Citations ({len(sources)} excerpts)"):
                    for i, src in enumerate(sources, start=1):
                        st.markdown(f"**{i}. Page {src['page']}** (relevance: `{src['score']:.2f}`)")
                        st.caption(src["snippet"])

st.caption("For educational purposes only. Not investment advice.")
