import time

from backend.config import ProviderName

# In-memory cooldown map: provider -> (expires_monotonic, reason)
_PROVIDER_COOLDOWNS: dict[ProviderName, tuple[float, str]] = {}


class DailyQuotaExceededError(RuntimeError):
    """Raised when an account-wide daily or billing quota is exhausted (retrying other models on this provider won't help)."""

    def __init__(self, provider: ProviderName, detail: str) -> None:
        super().__init__(detail)
        self.provider = provider


def mark_provider_cooldown(provider: ProviderName, seconds: int = 900, reason: str = "") -> None:
    _PROVIDER_COOLDOWNS[provider] = (time.monotonic() + seconds, reason)


def get_provider_cooldown(provider: ProviderName) -> str | None:
    entry = _PROVIDER_COOLDOWNS.get(provider)
    if not entry:
        return None
    expires_at, reason = entry
    if time.monotonic() >= expires_at:
        _PROVIDER_COOLDOWNS.pop(provider, None)
        return None
    return reason or f"{provider} is temporarily in cooldown."


def check_daily_quota_error(provider: ProviderName, exc: Exception) -> DailyQuotaExceededError | None:
    msg = str(exc).lower()
    if "free-models-per-day" in msg:
        detail = (
            "OpenRouter's free daily limit (50 requests/day) has been reached on this API key. "
            "Switch Provider in the sidebar to Auto, Groq (Free Tier), or Google Gemini (Free Tier), "
            "or add credits to your OpenRouter account."
        )
        mark_provider_cooldown(provider, seconds=900, reason=detail)
        return DailyQuotaExceededError(provider, detail)
    if "insufficient_quota" in msg or "exceeded your current quota" in msg:
        detail = (
            f"Your {provider} API key has exceeded its billing or daily quota. "
            "Switch Provider in the sidebar or check your provider billing/quota settings."
        )
        mark_provider_cooldown(provider, seconds=900, reason=detail)
        return DailyQuotaExceededError(provider, detail)
    return None
