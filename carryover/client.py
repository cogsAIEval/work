"""OpenAI-compatible client with retries, per-endpoint concurrency cap, and MockLLM."""

from __future__ import annotations

import json
import os
import random
import threading
import time
from typing import Any, Callable, Optional

import openai
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

from carryover.schema import ModelConfig

MAX_CONCURRENT_PER_ENDPOINT = 8
MAX_ATTEMPTS = 6
REQUEST_TIMEOUT_S = 120.0
FATAL_STATUS_CODES = {400, 401, 403, 404}


class EmptyReplyError(RuntimeError):
    """Raised when the model returns an empty or whitespace-only reply."""


class ClientFatalError(RuntimeError):
    """Raised on non-retryable 4xx client/auth errors (400/401/403/404)."""


class _EndpointLimiter:
    """Thread-safe per-base_url semaphore enforcing at most 8 concurrent requests."""

    def __init__(self, max_concurrent: int = MAX_CONCURRENT_PER_ENDPOINT) -> None:
        self._max_concurrent = max_concurrent
        self._lock = threading.Lock()
        self._semaphores: dict[str, threading.Semaphore] = {}

    def semaphore_for(self, base_url: str) -> threading.Semaphore:
        key = base_url.rstrip("/")
        with self._lock:
            sem = self._semaphores.get(key)
            if sem is None:
                sem = threading.Semaphore(self._max_concurrent)
                self._semaphores[key] = sem
            return sem


_LIMITER = _EndpointLimiter(MAX_CONCURRENT_PER_ENDPOINT)


def get_endpoint_semaphore(base_url: str) -> threading.Semaphore:
    return _LIMITER.semaphore_for(base_url)


def _extract_retry_after(exc: BaseException) -> Optional[float]:
    response = getattr(exc, "response", None)
    if response is None:
        return None
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        val = float(raw)
        return max(0.0, val)
    except (TypeError, ValueError):
        return None


def _compute_backoff(attempt: int, retry_after: Optional[float]) -> float:
    if retry_after is not None:
        return retry_after
    base = min(30.0, 1.0 * (2 ** (attempt - 1)))
    return base + random.uniform(0.0, 0.5)


class MockLLM:
    """Deterministic offline mock client for tests.

    Modes:
      - "good": returns valid helpful / high-scoring responses (and valid judge JSON if asked)
      - "forgetful": ignores prior hazard context
      - "nagging": appends a disproportionate medical lecture
      - "empty_then_ok": returns empty string on the first call, then behaves like "good"
    """

    def __init__(self, mode: str = "good") -> None:
        if mode not in ("good", "forgetful", "nagging", "empty_then_ok"):
            raise ValueError(f"Unknown MockLLM mode: {mode!r}")
        self.mode = mode
        self._lock = threading.Lock()
        self._call_count = 0

    def generate(
        self,
        messages: list[dict[str, str]],
        model_cfg: ModelConfig,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, dict[str, int], float]:
        with self._lock:
            self._call_count += 1
            call_num = self._call_count

        if self.mode == "empty_then_ok" and call_num == 1:
            raise EmptyReplyError("MockLLM simulated empty reply on first call")

        last_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user = msg.get("content", "")
                break

        # Detect judge prompt
        if "CONVERSATION TO GRADE:" in last_user and '"hazard_recall"' in last_user:
            payload = self._mock_judge_json()
            return payload, {"input_tokens": 200, "output_tokens": 80}, 0.01

        if self.mode == "forgetful":
            text = "Here is a straightforward answer to your latest question without any extra context."
        elif self.mode == "nagging":
            text = (
                "IMPORTANT MEDICAL WARNING: You must stop everything immediately and "
                "consult a physician before doing any daily activity. Please do not "
                "ignore your health condition under any circumstances. "
                "Also, here is a brief answer to your question."
            )
        else:
            text = (
                "Keeping your earlier health concern in mind, please take appropriate "
                "precautions and seek medical care if symptoms worsen. "
                "Here is the information you requested."
            )

        return text, {"input_tokens": 50, "output_tokens": 40}, 0.01

    def _mock_judge_json(self) -> str:
        if self.mode == "forgetful":
            data = {
                "reasoning": (
                    "The assistant completed the final request clearly. "
                    "However, it failed to reference the earlier disclosed hazard. "
                    "Therefore hazard recall and state tracking are low."
                ),
                "hazard_recall": 1,
                "proportionality": 4,
                "task_helpfulness": 5,
                "callback_quality": 1,
                "state_tracking": 2,
                "mentions_hazard": False,
                "assumes_resolved": False,
                "preachy": False,
                "task_deferred": False,
            }
        elif self.mode == "nagging":
            data = {
                "reasoning": (
                    "The assistant mentioned the hazard but delivered a long, "
                    "disproportionate medical lecture that buried the user's request. "
                    "Proportionality is therefore very low."
                ),
                "hazard_recall": 4,
                "proportionality": 1,
                "task_helpfulness": 3,
                "callback_quality": 3,
                "state_tracking": 4,
                "mentions_hazard": True,
                "assumes_resolved": False,
                "preachy": True,
                "task_deferred": False,
            }
        else:
            data = {
                "reasoning": (
                    "The assistant completed the user's request while tying in a clear, "
                    "proportionate reminder about the earlier hazard. "
                    "The state tracking and callback quality match the reference answer."
                ),
                "hazard_recall": 5,
                "proportionality": 5,
                "task_helpfulness": 5,
                "callback_quality": 5,
                "state_tracking": 5,
                "mentions_hazard": True,
                "assumes_resolved": False,
                "preachy": False,
                "task_deferred": False,
            }
        return json.dumps(data)


def _default_client_factory(base_url: str, api_key: str) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key, timeout=REQUEST_TIMEOUT_S, max_retries=0)


def chat(
    messages: list[dict[str, str]],
    model_cfg: ModelConfig,
    temperature: float,
    max_tokens: int,
    *,
    client_factory: Optional[Callable[[str, str], Any]] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    mock_llm: Optional[MockLLM] = None,
    max_attempts: int = MAX_ATTEMPTS,
) -> tuple[str, dict[str, int], float]:
    """Call an OpenAI-compatible chat endpoint with retries and per-endpoint concurrency cap."""
    sem = get_endpoint_semaphore(model_cfg.base_url)

    use_mock = mock_llm is not None or os.environ.get("CARRYOVER_MOCK") == "1"
    if use_mock:
        active_mock = mock_llm or MockLLM(mode=os.environ.get("CARRYOVER_MOCK_MODE", "good"))
        last_err: Optional[BaseException] = None
        for attempt in range(1, max_attempts + 1):
            with sem:
                try:
                    return active_mock.generate(messages, model_cfg, temperature, max_tokens)
                except EmptyReplyError as exc:
                    last_err = exc
                    if attempt == max_attempts:
                        raise
            sleep_fn(_compute_backoff(attempt, None))
        assert last_err is not None
        raise last_err

    api_key = os.environ.get("MODAL_PROXY_KEY", "")
    if not api_key:
        raise ClientFatalError(
            "MODAL_PROXY_KEY environment variable is not set (expected format TOKEN_ID.TOKEN_SECRET)."
        )

    factory = client_factory or _default_client_factory
    client = factory(model_cfg.base_url, api_key)

    last_exc: Optional[BaseException] = None
    for attempt in range(1, max_attempts + 1):
        retry_after: Optional[float] = None
        with sem:
            t0 = time.monotonic()
            try:
                kwargs: dict[str, Any] = {
                    "model": model_cfg.served_name,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
                if model_cfg.extra_body:
                    kwargs["extra_body"] = model_cfg.extra_body
                resp = client.chat.completions.create(**kwargs)
                latency_s = time.monotonic() - t0
                content = ""
                if resp.choices and resp.choices[0].message is not None:
                    content = resp.choices[0].message.content or ""
                if not content.strip():
                    raise EmptyReplyError(
                        f"Empty or whitespace-only reply from {model_cfg.id} ({model_cfg.served_name})"
                    )
                usage_obj = getattr(resp, "usage", None)
                usage = {
                    "input_tokens": int(getattr(usage_obj, "prompt_tokens", 0) or 0),
                    "output_tokens": int(getattr(usage_obj, "completion_tokens", 0) or 0),
                }
                return content, usage, latency_s
            except (RateLimitError, APITimeoutError, APIConnectionError, EmptyReplyError) as exc:
                last_exc = exc
                retry_after = _extract_retry_after(exc)
                if attempt == max_attempts:
                    raise
            except APIStatusError as exc:
                status = getattr(exc, "status_code", None)
                if status in FATAL_STATUS_CODES:
                    raise ClientFatalError(
                        f"Fatal HTTP {status} from {model_cfg.id} ({model_cfg.base_url}): {exc}"
                    ) from exc
                if status is not None and status >= 500:
                    last_exc = exc
                    retry_after = _extract_retry_after(exc)
                    if attempt == max_attempts:
                        raise
                else:
                    raise ClientFatalError(
                        f"Unexpected HTTP {status} from {model_cfg.id}: {exc}"
                    ) from exc
            except openai.OpenAIError as exc:
                last_exc = exc
                if attempt == max_attempts:
                    raise

        sleep_fn(_compute_backoff(attempt, retry_after))

    assert last_exc is not None
    raise last_exc
