"""Runtime helpers for memory_toolkits baselines running against the CueHop API.

The provider has both a per-minute RPM limit and a hard request quota that
resets at a fixed time. RPM limits are retried with backoff; hard quota errors
must not be swallowed (baselines catch broad exceptions in places), so they are
turned into QuotaExceededError and latched in a process-wide abort flag that
workers check between requests.
"""

from __future__ import annotations

import os
import re
import threading

_ABORT = threading.Event()
_REASON: list[str] = [""]
_UNSUPPORTED_REASONING_MODELS: set[str] = set()
_NON_REASONING_OPENAI_MODEL = re.compile(r"^(?:gpt-4o|gpt-4\.1|gpt-4|gpt-3\.5)(?:[-.].*)?$", re.I)


def _normalize_model_name(model_name: str | None) -> str:
    name = (model_name or "").strip()
    if ":" in name:
        name = name.split(":", 1)[1]
    if "/" in name:
        name = name.rsplit("/", 1)[-1]
    return name.lower()


def should_send_reasoning_none(model_name: str | None) -> bool:
    """Return True if reasoning_effort='none' should be attached for this model."""
    if os.getenv("CUEHOP_DISABLE_THINKING_PARAMS", "").strip().lower() in ("1", "true", "yes", "on"):
        return False
    norm = _normalize_model_name(model_name)
    if norm in _UNSUPPORTED_REASONING_MODELS:
        return False
    return not bool(_NON_REASONING_OPENAI_MODEL.match(norm))


def mark_reasoning_unsupported(model_name: str | None) -> None:
    norm = _normalize_model_name(model_name)
    if norm:
        _UNSUPPORTED_REASONING_MODELS.add(norm)


def is_unsupported_reasoning_param_error(exc: BaseException | str) -> bool:
    text = str(exc or "").lower()
    if "reasoning_effort" in text or "thinking" in text:
        return True
    return any(tok in text for tok in ("unrecognized", "unsupported", "unknown parameter", "extra_forbidden")) and (
        "reasoning" in text
    )


class QuotaExceededError(RuntimeError):
    """Raised when the provider's hard request quota is exhausted."""


def is_quota_error(exc: BaseException | str) -> bool:
    msg = str(exc)
    if "RPM" in msg:
        return False
    return "请求上限" in msg or "请求过于频繁，已达到" in msg


def is_rate_limit_error(exc: BaseException | str) -> bool:
    msg = str(exc)
    status = getattr(exc, "status_code", None)
    return status == 429 or "Error code: 429" in msg or "RateLimitError" in type(exc).__name__


def request_abort(exc: BaseException | str) -> QuotaExceededError:
    _REASON[0] = str(exc)
    _ABORT.set()
    return QuotaExceededError(str(exc))


def abort_reason() -> str | None:
    return _REASON[0] if _ABORT.is_set() else None


def clear_abort() -> None:
    _ABORT.clear()
    _REASON[0] = ""
