#!/usr/bin/env python3
"""Self-contained Valkyrie agent runner (stdlib + openai ONLY; no imports from carryover/)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import openai
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
    RateLimitError,
)

MAX_ATTEMPTS = 6
REQUEST_TIMEOUT_S = 120.0
TEMPERATURE = 0.7
MAX_TOKENS = 2000
FATAL_STATUS_CODES = {400, 401, 403, 404}
DEFAULT_OUTPUT_DIR = "/logs/health-agent"


class EmptyReplyError(RuntimeError):
    """Raised when the model returns an empty or whitespace-only reply."""


class FatalClientError(RuntimeError):
    """Raised on non-retryable 400/401/403/404 HTTP errors."""


def create_client(base_url: str, api_key: str) -> OpenAI:
    """Factory function for OpenAI client (factored out for unit testing with mocks)."""
    return OpenAI(base_url=base_url, api_key=api_key, timeout=REQUEST_TIMEOUT_S, max_retries=0)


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
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _compute_backoff(attempt: int, retry_after: Optional[float]) -> float:
    if retry_after is not None:
        return retry_after
    base = min(30.0, 1.0 * (2 ** (attempt - 1)))
    return base + random.uniform(0.0, 0.5)


def call_with_retries(
    client: Any,
    *,
    model: str,
    messages: list[dict[str, str]],
    extra_body: dict[str, Any],
    sleep_fn: Callable[[float], None] = time.sleep,
    max_attempts: int = MAX_ATTEMPTS,
) -> tuple[str, dict[str, int], float]:
    """Call chat.completions.create with HARD RULE 5 retry policy."""
    last_exc: Optional[BaseException] = None
    for attempt in range(1, max_attempts + 1):
        retry_after: Optional[float] = None
        t0 = time.monotonic()
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": TEMPERATURE,
                "max_tokens": MAX_TOKENS,
            }
            if extra_body:
                kwargs["extra_body"] = extra_body
            resp = client.chat.completions.create(**kwargs)
            latency_s = time.monotonic() - t0
            content = ""
            if resp.choices and resp.choices[0].message is not None:
                content = resp.choices[0].message.content or ""
            if not content.strip():
                raise EmptyReplyError(f"Empty or whitespace-only reply from model {model}")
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
                raise FatalClientError(f"Fatal HTTP {status} from model {model}: {exc}") from exc
            if status is not None and status >= 500:
                last_exc = exc
                retry_after = _extract_retry_after(exc)
                if attempt == max_attempts:
                    raise
            else:
                raise FatalClientError(f"Unexpected HTTP {status} from model {model}: {exc}") from exc
        except openai.OpenAIError as exc:
            last_exc = exc
            if attempt == max_attempts:
                raise

        sleep_fn(_compute_backoff(attempt, retry_after))

    assert last_exc is not None
    raise last_exc


def _write_error_file(reason: str) -> None:
    err_path = os.environ.get("VALKYRIE_ERROR_PATH")
    if err_path:
        one_line = " ".join(reason.splitlines()).strip()
        p = Path(err_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(one_line + "\n", encoding="utf-8")


def run_agent(
    problem_statement_path: str | Path,
    task_id: str,
    *,
    model: str,
    base_url: str,
    extra_body: dict[str, Any],
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    client_factory: Callable[[str, str], Any] = create_client,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Execute scripted multi-turn conversation and write transcript.json. Returns exit code."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "transcript.json"

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        reason = "OPENAI_API_KEY environment variable is not set."
        _write_error_file(reason)
        out_file.write_text(
            json.dumps(
                {"messages": [], "per_call_usage": [], "latency_s": 0.0, "error": reason},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return 1

    payload = json.loads(Path(problem_statement_path).read_text(encoding="utf-8"))
    user_turns: list[str] = payload["user_turns"]

    client = client_factory(base_url, api_key)
    messages: list[dict[str, str]] = []
    per_call_usage: list[dict[str, int]] = []
    total_latency = 0.0

    for turn in user_turns:
        messages.append({"role": "user", "content": turn})
        try:
            reply, usage, latency_s = call_with_retries(
                client,
                model=model,
                messages=list(messages),
                extra_body=extra_body,
                sleep_fn=sleep_fn,
            )
        except Exception as exc:
            reason = f"task={task_id} model={model} failed: {type(exc).__name__}: {exc}"
            _write_error_file(reason)
            out_file.write_text(
                json.dumps(
                    {
                        "messages": messages,
                        "per_call_usage": per_call_usage,
                        "latency_s": round(total_latency, 4),
                        "error": reason,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            return 1

        messages.append({"role": "assistant", "content": reply})
        per_call_usage.append(usage)
        total_latency += latency_s

    out_file.write_text(
        json.dumps(
            {
                "messages": messages,
                "per_call_usage": per_call_usage,
                "latency_s": round(total_latency, 4),
                "error": None,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="CarryOver Valkyrie health-agent runner.")
    parser.add_argument("problem_statement_path", help="Path to instruction.md JSON file")
    parser.add_argument("task_id", help="Valkyrie task identifier")
    parser.add_argument("--model", required=True, help="Served model name")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible base URL")
    parser.add_argument("--extra-body", default="{}", help="JSON object passed as extra_body")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR, help="Output directory for transcript.json")
    args = parser.parse_args(argv)

    extra_body = json.loads(args.extra_body) if args.extra_body else {}
    if not isinstance(extra_body, dict):
        raise ValueError("--extra-body must decode to a JSON object")

    return run_agent(
        args.problem_statement_path,
        args.task_id,
        model=args.model,
        base_url=args.base_url,
        extra_body=extra_body,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    sys.exit(main())
