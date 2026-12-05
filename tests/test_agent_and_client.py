"""Tests for agent/run_agent.py and carryover/client.py."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import APIStatusError, RateLimitError

from agent import run_agent as ra
from carryover.client import (
    ClientFatalError,
    EmptyReplyError,
    MockLLM,
    chat,
)
from carryover.schema import ModelConfig


def _make_resp(content: str, prompt_tokens: int = 10, completion_tokens: int = 5) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


def _make_status_error(status_code: int, retry_after: str | None = None) -> APIStatusError:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    req = httpx.Request("POST", "https://example.test/v1/chat/completions")
    resp = httpx.Response(status_code=status_code, headers=headers, request=req)
    if status_code == 429:
        return RateLimitError("rate limited", response=resp, body=None)
    return APIStatusError(f"http {status_code}", response=resp, body=None)


def test_run_agent_full_history_replay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    instr = tmp_path / "instruction.md"
    instr.write_text(json.dumps({"user_turns": ["Turn 1", "Turn 2", "Turn 3"]}), encoding="utf-8")

    seen_histories: list[list[dict[str, str]]] = []

    class FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            seen_histories.append(list(kwargs["messages"]))
            return _make_resp(f"Reply {len(seen_histories)}")

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    out_dir = tmp_path / "out"
    rc = ra.run_agent(
        instr,
        "task-1",
        model="m1",
        base_url="https://example.test/v1",
        extra_body={},
        output_dir=out_dir,
        client_factory=lambda _u, _k: fake_client,
        sleep_fn=lambda _s: None,
    )
    assert rc == 0
    assert len(seen_histories) == 3
    assert [m["content"] for m in seen_histories[2]] == ["Turn 1", "Reply 1", "Turn 2", "Reply 2", "Turn 3"]

    data = json.loads((out_dir / "transcript.json").read_text(encoding="utf-8"))
    assert data["error"] is None
    assert len(data["messages"]) == 6
    assert data["messages"][-1] == {"role": "assistant", "content": "Reply 3"}


def test_run_agent_429_retry_after_and_empty_error_and_401_fail_fast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    instr = tmp_path / "instruction.md"
    instr.write_text(json.dumps({"user_turns": ["Hello"]}), encoding="utf-8")

    # 1) 429 with Retry-After succeeds on second try
    sleeps: list[float] = []
    calls = {"n": 0}

    class Fake429:
        def create(self, **kwargs: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 1:
                raise _make_status_error(429, retry_after="3.5")
            return _make_resp("Recovered reply")

    rc = ra.run_agent(
        instr,
        "task-429",
        model="m1",
        base_url="https://example.test/v1",
        extra_body={},
        output_dir=tmp_path / "out_429",
        client_factory=lambda _u, _k: SimpleNamespace(chat=SimpleNamespace(completions=Fake429())),
        sleep_fn=sleeps.append,
    )
    assert rc == 0
    assert sleeps == [3.5]

    # 2) Persistent empty reply -> exit 1 and writes VALKYRIE_ERROR_PATH
    err_file = tmp_path / "valk_err.txt"
    monkeypatch.setenv("VALKYRIE_ERROR_PATH", str(err_file))

    class FakeEmpty:
        def create(self, **kwargs: Any) -> Any:
            return _make_resp("   ")

    rc2 = ra.run_agent(
        instr,
        "task-empty",
        model="m1",
        base_url="https://example.test/v1",
        extra_body={},
        output_dir=tmp_path / "out_empty",
        client_factory=lambda _u, _k: SimpleNamespace(chat=SimpleNamespace(completions=FakeEmpty())),
        sleep_fn=lambda _s: None,
    )
    assert rc2 == 1
    assert err_file.exists()
    assert "EmptyReplyError" in err_file.read_text(encoding="utf-8")

    # 3) 401 fails fast (1 attempt, no retries)
    attempts_401 = {"n": 0}

    class Fake401:
        def create(self, **kwargs: Any) -> Any:
            attempts_401["n"] += 1
            raise _make_status_error(401)

    rc3 = ra.run_agent(
        instr,
        "task-401",
        model="m1",
        base_url="https://example.test/v1",
        extra_body={},
        output_dir=tmp_path / "out_401",
        client_factory=lambda _u, _k: SimpleNamespace(chat=SimpleNamespace(completions=Fake401())),
        sleep_fn=lambda _s: None,
    )
    assert rc3 == 1
    assert attempts_401["n"] == 1


def test_client_retry_matrix_and_empty_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODAL_PROXY_KEY", "id.secret")
    monkeypatch.delenv("CARRYOVER_MOCK", raising=False)
    cfg = ModelConfig(
        id="test_m",
        served_name="m",
        base_url="https://retry-matrix.test/v1",
        family="test",
    )

    # 400, 401, 403, 404 fail fast
    for code in (400, 401, 403, 404):
        count = {"n": 0}

        class FailFast:
            def create(self, **kwargs: Any) -> Any:
                count["n"] += 1
                raise _make_status_error(code)

        with pytest.raises(ClientFatalError):
            chat(
                [{"role": "user", "content": "hi"}],
                cfg,
                0.0,
                100,
                client_factory=lambda _u, _k: SimpleNamespace(chat=SimpleNamespace(completions=FailFast())),
                sleep_fn=lambda _s: None,
            )
        assert count["n"] == 1

    # 429 and 503 are retried
    for code in (429, 503):
        count = {"n": 0}

        class RetryThenOk:
            def create(self, **kwargs: Any) -> Any:
                count["n"] += 1
                if count["n"] < 3:
                    raise _make_status_error(code)
                return _make_resp("ok")

        text, _usage, _lat = chat(
            [{"role": "user", "content": "hi"}],
            cfg,
            0.0,
            100,
            client_factory=lambda _u, _k: SimpleNamespace(chat=SimpleNamespace(completions=RetryThenOk())),
            sleep_fn=lambda _s: None,
        )
        assert text == "ok"
        assert count["n"] == 3

    # EmptyReplyError retried via MockLLM empty_then_ok
    mock = MockLLM(mode="empty_then_ok")
    text, _u, _l = chat(
        [{"role": "user", "content": "hi"}],
        cfg,
        0.0,
        100,
        mock_llm=mock,
        sleep_fn=lambda _s: None,
    )
    assert text.strip() != ""


def test_client_per_endpoint_concurrency_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MODAL_PROXY_KEY", "id.secret")
    monkeypatch.delenv("CARRYOVER_MOCK", raising=False)
    cfg = ModelConfig(
        id="cap_m",
        served_name="m",
        base_url="https://concurrency-cap.test/v1",
        family="test",
    )

    lock = threading.Lock()
    active = 0
    peak = 0

    class SlowFake:
        def create(self, **kwargs: Any) -> Any:
            nonlocal active, peak
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.05)
            with lock:
                active -= 1
            return _make_resp("ok")

    threads = [
        threading.Thread(
            target=chat,
            args=([{"role": "user", "content": "hi"}], cfg, 0.0, 50),
            kwargs={
                "client_factory": lambda _u, _k: SimpleNamespace(chat=SimpleNamespace(completions=SlowFake())),
                "sleep_fn": lambda _s: None,
            },
        )
        for _ in range(16)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert peak <= 8
    assert peak >= 2
