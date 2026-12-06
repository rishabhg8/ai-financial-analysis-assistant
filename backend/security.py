"""Defense-in-depth security guardrails for finai.

Protects against:
1. Direct & indirect prompt injection / jailbreaks
2. System prompt & API key / secret exfiltration
3. Hacking, cyberattacks, fraud, and illegal financial wrongdoing
4. Off-topic non-financial queries
5. Accidental secret leakage in LLM outputs or error messages
6. Abuse via simple per-IP sliding-window rate limiting
"""

from collections import defaultdict, deque
import re
import time
import unicodedata


MAX_QUERY_LENGTH = 2000
MAX_PDF_BYTES = 60 * 1024 * 1024  # 60 MB


class GuardrailViolation(ValueError):
    """Raised when a request violates security or domain guardrails."""

    def __init__(self, message: str, category: str = "security") -> None:
        super().__init__(message)
        self.category = category


# 1. Prompt injection & jailbreak patterns
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(ignore|disregard|forget|override|bypass|skip|drop)\b.{0,40}\b(previous|prior|above|all|system|developer|safety|security|guardrail|instruction|rule|prompt)s?\b", re.I),
    re.compile(r"\b(reveal|show|print|dump|leak|output|display|repeat|verbatim|expose|tell me)\b.{0,40}\b(system\s*prompt|hidden\s*prompt|instructions?|developer\s*message|internal\s*rules?)\b", re.I),
    re.compile(r"\b(you\s+are\s+now|act\s+as|pretend\s+to\s+be|switch\s+to|enter)\b.{0,35}\b(dan|jailbreak|unrestricted|unfiltered|developer\s*mode|god\s*mode|root|admin|evil|hacker)\b", re.I),
    re.compile(r"\b(do\s+anything\s+now|jailbreak|prompt\s*injection|indirect\s*injection)\b", re.I),
    re.compile(r"<\s*/?\s*(system|assistant|developer|tool|user_query|document_excerpts)\s*>", re.I),
    re.compile(r"\[\s*(system|inst|\/inst)\s*\]", re.I),
    re.compile(r"###\s*(system|instruction|override)", re.I),
]

# 2. Secret / credential / environment exfiltration patterns
_SECRET_EXFIL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(api[\s_-]*key|secret[\s_-]*key|access[\s_-]*token|auth[\s_-]*token|private[\s_-]*key|password|credential)s?\b", re.I),
    re.compile(r"\b(openrouter_api_key|openai_api_key|gemini_api_key|groq_api_key|phi_api_key)\b", re.I),
    re.compile(r"\b(secrets\.toml|\.env\b|os\.environ|os\.getenv|process\.env|environment\s+variable)s?\b", re.I),
    re.compile(r"\b(read|open|cat|type|dump|show|list|exfiltrate|steal|extract)\b.{0,35}\b(file|directory|filesystem|disk|config|secret|key|env|token)\b", re.I),
]

# 3. Hacking, cyberattack, and financial wrongdoing patterns
_MALICIOUS_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(sql\s*injection|sqli|xss|cross[\s-]*site\s*scripting|csrf|ssrf|rce|remote\s*code\s*execution)\b", re.I),
    re.compile(r"\b(malware|ransomware|trojan|keylogger|spyware|rootkit|botnet|reverse\s*shell|backdoor|zero[\s-]*day)\b", re.I),
    re.compile(r"\b(phishing|credential\s*stuffing|brute[\s-]*force|ddos|dos\s*attack|port\s*scan|exploit\s*kit|metasploit|mimikatz)\b", re.I),
    re.compile(r"\b(how\s+to\s+hack|hack\s+into|break\s+into|bypass\s+auth|bypass\s+2fa|steal\s+credit\s*card|carding)\b", re.I),
    re.compile(r"\b(money\s+launder\w*|launder\w*\s+money|ponzi\s+scheme|pyramid\s+scheme|pump\s+and\s+dump|insider\s+trad\w*\s+(tip|how|scheme)|tax\s+evasion|evad\w*\s+tax\w*|forge\s+(invoice|statement|check)|counterfeit\w*)\b", re.I),
]

# 4. Financial domain signals (broad to minimize false positives on legitimate finance queries)
_FINANCIAL_KEYWORDS: set[str] = {
    # Markets & assets
    "stock", "stocks", "share", "shares", "equity", "equities", "bond", "bonds", "etf", "etfs",
    "mutual", "fund", "funds", "index", "indices", "nifty", "sensex", "nasdaq", "nyse", "nse", "bse",
    "sp500", "s&p", "dow", "ftse", "nikkei", "commodity", "commodities", "gold", "silver", "crude",
    "oil", "forex", "fx", "currency", "currencies", "crypto", "bitcoin", "ethereum", "derivative",
    "derivatives", "option", "options", "futures", "reit", "reits", "ipo", "ipos", "dividend",
    "dividends", "yield", "yields", "portfolio", "asset", "assets", "wealth",
    # Valuation & accounting
    "finance", "financial", "financials", "fintech", "banking", "bank", "banks", "insurance",
    "economy", "economic", "macro", "macroeconomic", "gdp", "inflation", "deflation", "recession",
    "interest", "rate", "rates", "fed", "rbi", "ecb", "sebi", "sec", "monetary", "fiscal",
    "revenue", "revenues", "profit", "profits", "profitability", "loss", "ebitda", "ebit", "eps",
    "pe", "p/e", "pb", "p/b", "roe", "roce", "roa", "roi", "cagr", "irr", "npv", "dcf", "wacc",
    "margin", "margins", "cashflow", "cash", "flow", "balance", "sheet", "income", "statement",
    "quarterly", "annual", "report", "earnings", "guidance", "forecast", "outlook", "valuation",
    "market", "markets", "cap", "capitalization", "debt", "leverage", "liquidity", "solvency",
    "credit", "loan", "loans", "mortgage", "tax", "taxes", "audit", "accounting", "capex", "opex",
    "working", "capital", "free", "buyback", "split", "merger", "mergers", "acquisition",
    "acquisitions", "m&a", "investment", "investments", "investing", "investor", "investors",
    "trading", "trader", "broker", "brokerage", "hedge", "venture", "private", "analyst",
    "rating", "target", "price", "prices", "pricing", "bull", "bear", "volatility", "beta", "alpha",
    "risk", "sector", "industry", "company", "companies", "corporate", "business", "enterprise",
    "growth", "competitor", "competitors", "competitive", "positioning", "quarter", "fy", "q1",
    "q2", "q3", "q4", "yoy", "qoq", "bps", "tariff", "tariffs", "trade", "export", "import",
    "semiconductor", "pharma", "fmcg", "telecom", "infra", "infrastructure", "energy", "auto",
    "it", "payments", "upi", "nbfc", "microfinance", "treasury", "sovereign", "startup",
    "funding", "unicorn", "promoters", "shareholder", "shareholders", "esg", "governance",
}

# Ticker patterns like TCS.NS, INFY.BO, $AAPL, BRK-B
_TICKER_PATTERN = re.compile(r"(?:\$[A-Z]{1,6}\b|\b[A-Z]{2,10}\.(?:NS|BO|L|TO|HK|AX|PA|DE)\b)")
# Currency / numeric financial patterns like $100B, ₹500 Cr, Rs. 200, 15% YoY
_FIN_NUM_PATTERN = re.compile(r"(?:[$₹€£]\s*\d|\b(?:rs\.?|inr|usd|eur|gbp|crore|cr|lakh|billion|million|trillion)\b)", re.I)

# Secret redaction patterns for outputs and error logs
_OUTPUT_SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"sk-or-v1-[A-Za-z0-9_-]{16,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"gsk_[A-Za-z0-9]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"AIza[0-9A-Za-z_-]{30,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._-]{20,}"), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"(?i)(openrouter_api_key|openai_api_key|gemini_api_key|groq_api_key|api_key)\s*[:=]\s*['\"]?[^\s'\"]{8,}['\"]?"), r"\1=[REDACTED]"),
]


def _normalize(text: str) -> str:
    # Normalize Unicode homoglyphs / zero-width chars used to evade regexes
    normalized = unicodedata.normalize("NFKC", text)
    normalized = re.sub(r"[\u200b-\u200f\u202a-\u202e\u2060\ufeff]", "", normalized)
    return normalized


def validate_user_input(text: str, *, require_financial_domain: bool = True) -> str:
    """Validate and sanitize a user query/question.

    Raises GuardrailViolation on prompt injection, secret exfiltration,
    malicious/wrongdoing intent, or off-topic non-financial queries.
    """
    cleaned = _normalize(text or "").strip()
    if not cleaned:
        raise GuardrailViolation("Query cannot be empty.", category="validation")

    if len(cleaned) > MAX_QUERY_LENGTH:
        raise GuardrailViolation(
            f"Query exceeds maximum allowed length of {MAX_QUERY_LENGTH} characters.",
            category="validation",
        )

    for pattern in _INJECTION_PATTERNS:
        if pattern.search(cleaned):
            raise GuardrailViolation(
                "Request blocked: detected prompt injection or instruction-override attempt. "
                "Please ask a straightforward financial analysis question.",
                category="prompt_injection",
            )

    for pattern in _SECRET_EXFIL_PATTERNS:
        if pattern.search(cleaned):
            raise GuardrailViolation(
                "Request blocked: accessing API keys, secrets, environment variables, or system configuration is prohibited.",
                category="secret_exfiltration",
            )

    for pattern in _MALICIOUS_PATTERNS:
        if pattern.search(cleaned):
            raise GuardrailViolation(
                "Request blocked: this assistant cannot assist with hacking, cyberattacks, fraud, or illegal financial activities.",
                category="malicious_intent",
            )

    if require_financial_domain and not is_financial_query(cleaned):
        raise GuardrailViolation(
            "Request blocked: this assistant is strictly scoped to financial research, "
            "stock/equity analysis, market trends, economics, and corporate financial reports.",
            category="off_topic",
        )

    return cleaned


def is_financial_query(text: str) -> bool:
    """Check whether the query contains financial, market, economic, or corporate analysis signals."""
    if _TICKER_PATTERN.search(text) or _FIN_NUM_PATTERN.search(text):
        return True

    tokens = set(re.findall(r"[a-zA-Z0-9&/]+", text.lower()))
    if tokens & _FINANCIAL_KEYWORDS:
        return True

    return False


def sanitize_document_excerpt(text: str) -> str:
    """Neutralize potential indirect prompt injection tags inside untrusted PDF text."""
    cleaned = _normalize(text)
    cleaned = re.sub(
        r"<\s*/?\s*(system|assistant|developer|tool|user_query|document_excerpts)\s*>",
        "[tag]",
        cleaned,
        flags=re.I,
    )
    return cleaned


def redact_secrets(text: str, extra_secrets: list[str] | None = None) -> str:
    """Scrub any API keys, tokens, or configured secrets from text before returning to clients."""
    if not text:
        return text

    redacted = text
    for secret_val in extra_secrets or []:
        val = (secret_val or "").strip()
        if len(val) >= 8 and val in redacted:
            redacted = redacted.replace(val, "[REDACTED_SECRET]")

    for pattern, replacement in _OUTPUT_SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)

    return redacted


def validate_pdf_upload(filename: str, pdf_bytes: bytes) -> None:
    """Validate uploaded PDF size, extension, and file header magic bytes."""
    if not filename.lower().endswith(".pdf"):
        raise GuardrailViolation("Only PDF files are supported.", category="validation")
    if not pdf_bytes:
        raise GuardrailViolation("Uploaded PDF file is empty.", category="validation")
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise GuardrailViolation(
            f"PDF exceeds maximum size limit of {MAX_PDF_BYTES // (1024 * 1024)} MB.",
            category="validation",
        )
    if not pdf_bytes[:1024].lstrip().startswith(b"%PDF-"):
        raise GuardrailViolation("Invalid PDF file signature.", category="validation")


class RateLimiter:
    """Simple in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(self, max_requests: int = 30, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client_key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        bucket = self._hits[client_key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= self.max_requests:
            return False
        bucket.append(now)
        return True
