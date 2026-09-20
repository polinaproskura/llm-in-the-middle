"""Hash-based disk cache for LLM completions.

Key derivation follows the convention in CLAUDE.md: hash (model, messages,
temperature, plus any other kwargs that affect output). A cache hit returns
the stored completion payload without an API call.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

import litellm


# Groq free tier is ~30 RPM per model. We pace below that to leave headroom
# for retries. Increase only after upgrading the account.
DEFAULT_RPM = 28

_rate_lock = threading.Lock()
_call_times: dict[str, deque[float]] = defaultdict(deque)

# Models that have rejected `temperature` outright (e.g. Claude Sonnet 5).
# Populated lazily on first failure so we don't hardcode a model list that
# will go stale.
_no_temperature: set[str] = set()


def _wait_for_slot(model: str, rpm: int = DEFAULT_RPM) -> None:
    """Block until this model has a free slot in the rolling 60s window."""
    while True:
        with _rate_lock:
            window = _call_times[model]
            now = time.monotonic()
            while window and now - window[0] >= 60.0:
                window.popleft()
            if len(window) < rpm:
                window.append(now)
                return
            sleep_for = 60.0 - (now - window[0]) + 0.05
        time.sleep(max(0.1, sleep_for))


class CompletionCache:
    def __init__(self, cache_dir: Path):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _key(self, payload: dict) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, payload: dict) -> dict | None:
        path = self._path(self._key(payload))
        if path.exists():
            return json.loads(path.read_text())
        return None

    def set(self, payload: dict, value: dict) -> None:
        path = self._path(self._key(payload))
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2))


def cached_completion(
    cache: CompletionCache | None,
    *,
    model: str,
    messages: list[dict],
    temperature: float,
    **kwargs: Any,
) -> tuple[str, str | None, bool]:
    """Run litellm.completion with optional caching.

    Returns (content, reasoning_content, cache_hit). reasoning_content is
    populated when the provider returns a separate reasoning trace (e.g.
    Groq's reasoning_format=parsed for Qwen3).
    """
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "kwargs": {k: kwargs[k] for k in sorted(kwargs)},
    }
    if cache is not None:
        hit = cache.get(payload)
        if hit is not None:
            return hit["content"], hit.get("reasoning_content"), True

    resp = _completion_with_retry(
        model=model,
        messages=messages,
        temperature=temperature,
        **kwargs,
    )
    msg = resp.choices[0].message
    content = msg.content or ""
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or None
    if reasoning == "":
        reasoning = None
    record = {"content": content, "reasoning_content": reasoning, "model": model}
    if cache is not None:
        cache.set(payload, record)
    return content, reasoning, False


class TPDExhausted(Exception):
    """Raised when a Groq tokens-per-day cap has been hit. Caller should
    stop the entire sweep and resume after the daily reset (midnight UTC)."""

    def __init__(self, model: str, message: str):
        super().__init__(f"TPD exhausted for {model}: {message}")
        self.model = model


def _is_tpd_error(e: Exception) -> bool:
    s = str(e).lower()
    return "tokens per day" in s or '"tpd"' in s or "tpd):" in s


def _completion_with_retry(**kwargs: Any) -> Any:
    """Retry on rate-limit + transient errors with exponential backoff.

    Fails fast on TPD (tokens-per-day) errors via TPDExhausted — those won't
    recover within a sensible retry window, so spending 50s on backoff is pure
    waste. The orchestrator catches TPDExhausted to halt the sweep cleanly.
    """
    model = kwargs.get("model", "")
    if model in _no_temperature:
        kwargs.pop("temperature", None)
    delays = [2, 5, 12, 30]
    for i, delay in enumerate([0] + delays):
        if delay:
            time.sleep(delay)
        _wait_for_slot(model)
        try:
            return litellm.completion(**kwargs)
        except litellm.BadRequestError as e:
            if "temperature" in kwargs and "deprecated" in str(e).lower():
                _no_temperature.add(model)
                kwargs.pop("temperature", None)
                continue
            raise
        except litellm.RateLimitError as e:
            if _is_tpd_error(e):
                raise TPDExhausted(model, str(e)[:300]) from e
            if i == len(delays):
                raise
            continue
        except (litellm.InternalServerError, litellm.APIConnectionError, litellm.Timeout):
            if i == len(delays):
                raise
            continue
    raise RuntimeError("unreachable")
