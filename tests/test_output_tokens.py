# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for how long FinTyche lets a reply be (`max_tokens`).

Each kind of call asks for what its replies need, at most the model's own
limit; a call cut off anyway is retried once at the model's limit. A
max_tokens the user set is used as given.
"""

from __future__ import annotations

import asyncio
import json
import sys
import types

import pytest

from jupyter_ai_fintyche import core, persona as p

_CLAUDE = {"max_input_tokens": 1_000_000, "max_output_tokens": 128_000}
_GPT_OSS = {"max_input_tokens": 128_000, "max_output_tokens": 16_384}


# The thinking budgets LiteLLM gives each `reasoning_effort` for Claude.
_CONSTANTS = types.SimpleNamespace(
    DEFAULT_REASONING_EFFORT_HIGH_THINKING_BUDGET=4096,
    DEFAULT_REASONING_EFFORT_MAX_THINKING_BUDGET=16384,
)


def _info(info):
    return lambda model: dict(info)


@pytest.fixture
def model_info(monkeypatch):
    def use(info):
        if info is None:
            def unknown(model):
                raise Exception("unknown model")

            fake = unknown
        else:
            fake = _info(info)
        monkeypatch.setitem(
            sys.modules, "litellm", types.SimpleNamespace(get_model_info=fake, constants=_CONSTANTS)
        )

    return use


def test_each_kind_of_call_gets_its_own_limit_and_a_retry_at_the_model_limit(model_info):
    model_info(_CLAUDE)
    code, retry = core._output_token_plan("claude", {}, "code")
    assert code["max_tokens"] == 16384 and retry == 128_000
    short, retry = core._output_token_plan("claude", {}, "short")
    assert short["max_tokens"] == 4096 and retry == 128_000


def test_the_limit_never_exceeds_the_model_and_there_is_nothing_to_retry_with(model_info):
    model_info(_GPT_OSS)
    kwargs, retry = core._output_token_plan("gpt-oss", {}, "code")
    assert kwargs["max_tokens"] == 16_384 and retry is None


def test_a_user_max_tokens_is_used_as_given(model_info):
    model_info(_CLAUDE)
    kwargs, retry = core._output_token_plan("claude", {"max_tokens": 1000, "temperature": 0}, "code")
    assert kwargs == {"max_tokens": 1000, "temperature": 0} and retry is None


def test_the_environment_setting_is_used_as_given(model_info, monkeypatch):
    model_info(_CLAUDE)
    monkeypatch.setenv("FINTYCHE_MAX_TOKENS", "2000")
    assert core._output_token_plan("claude", {}, "code") == ({"max_tokens": 2000}, None)
    monkeypatch.setenv("FINTYCHE_MAX_TOKENS", "0")
    assert core._output_token_plan("claude", {}, "code") == ({}, None)


@pytest.mark.parametrize(
    ("kwargs", "kind", "expected"),
    [
        # Bedrock rejects a max_tokens that isn't above the thinking budget, so
        # the budget gets room on top of what the reply needs.
        ({"thinking": {"type": "enabled", "budget_tokens": 8000}}, "code", 16384 + 8000),
        ({"reasoning_effort": "high"}, "short", 4096 + 4096),
        ({"reasoning_effort": "max"}, "code", 16384 + 16384),
        # no budget: what the reply needs
        ({"thinking": {"type": "disabled"}}, "code", 16384),
        ({"thinking": {"type": "adaptive"}}, "code", 16384),
        ({"reasoning_effort": "none"}, "code", 16384),
        ({"reasoning_effort": False}, "short", 4096),
    ],
)
def test_a_thinking_budget_gets_room_on_top(model_info, kwargs, kind, expected):
    model_info(_CLAUDE)
    sent, retry = core._output_token_plan("claude", kwargs, kind)
    assert sent == {**kwargs, "max_tokens": expected} and retry == 128_000


def test_reasoning_effort_has_no_budget_outside_claude(model_info):
    model_info(_GPT_OSS)
    # LiteLLM passes `reasoning_effort` to gpt-oss as is, with no thinking budget.
    sent, retry = core._output_token_plan("gpt-oss", {"reasoning_effort": "max"}, "short")
    assert sent["max_tokens"] == 4096 and retry == 16_384


@pytest.mark.parametrize(
    "kwargs", [{"reasoning_effort": "max"}, {"thinking": {"type": "enabled", "budget_tokens": 16000}}]
)
def test_a_model_limit_below_the_budget_leaves_max_tokens_to_litellm(model_info, kwargs):
    # LiteLLM lists Claude 3.7 Sonnet at 8,192: capping there would send a
    # max_tokens under the budget, which Bedrock rejects.
    model_info({"max_input_tokens": 200_000, "max_output_tokens": 8192})
    assert core._output_token_plan("claude-3-7", kwargs, "code") == (kwargs, None)


def test_the_environment_setting_wins_over_reasoning(model_info, monkeypatch):
    model_info(_CLAUDE)
    monkeypatch.setenv("FINTYCHE_MAX_TOKENS", "32000")
    kwargs = {"reasoning_effort": "high"}
    assert core._output_token_plan("claude", kwargs, "code") == ({**kwargs, "max_tokens": 32000}, None)


def test_the_model_limit_comes_from_max_output_tokens_only(model_info):
    # LiteLLM's older `max_tokens` field holds the input size for some models,
    # which would make the retry ask for more than the model can write.
    model_info({"max_input_tokens": 200_000, "max_tokens": 200_000})
    assert core._output_token_plan("old-model", {}, "code") == ({}, None)


def test_nothing_is_sent_when_the_output_limit_is_listed_as_the_whole_window(model_info):
    # LiteLLM lists Llama 3 on Bedrock as 8,192 in and out; Bedrock allows less.
    model_info({"max_input_tokens": 8192, "max_output_tokens": 8192})
    assert core._output_token_plan("llama3", {}, "code") == ({}, None)


def test_nothing_is_sent_for_an_unknown_model(model_info):
    model_info(None)
    assert core._output_token_plan("mystery", {}, "code") == ({}, None)


# ---------------------------------------------------------------------------
# Calls
# ---------------------------------------------------------------------------


class _Agent(p.FinTychePersona):
    def __init__(self):
        self.messages: list[str] = []
        self.notices: list[tuple[str, str]] = []
        self._init_state(p._MODE_ASK)

    def send_message(self, body: str) -> None:
        self.messages.append(body)

    def _on_notice(self, kind: str, text: str) -> None:
        self.notices.append((kind, text))

    def set_status(self, status: str = "") -> None:
        pass

    def clear_status(self) -> None:
        pass

    model_kwargs: dict = {}

    def _resolve_model(self):
        return "claude", dict(self.model_kwargs)


def _response(content: str, finish: str):
    message = types.SimpleNamespace(content=content)
    return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message, finish_reason=finish)])


@pytest.fixture
def llm(monkeypatch):
    """A fake litellm whose replies are `(content, finish_reason)` pairs, or
    an exception to raise."""

    def make(replies, info=_CLAUDE):
        calls: list[dict] = []

        async def acompletion(model, messages, **kwargs):
            calls.append(kwargs)
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            content, finish = reply
            return _response(content, finish)

        monkeypatch.setitem(
            sys.modules,
            "litellm",
            types.SimpleNamespace(
                acompletion=acompletion, get_model_info=_info(info), constants=_CONSTANTS
            ),
        )
        return calls

    return make


def _extract(agent):
    backend = p._BACKENDS["quantlib"]
    return asyncio.run(agent._extract_snippet(backend, "Date", "a date"))


def test_a_cut_off_reply_is_retried_once_at_the_model_limit(llm):
    pytest.importorskip("QuantLib")
    good = json.dumps({"status": "ok", "code": "result = ql.Date(1, 1, 2027)"})
    calls = llm([('{"status": "ok", "co', "length"), (good, "stop")])
    parsed = _extract(_Agent())
    assert parsed["code"] == "result = ql.Date(1, 1, 2027)"
    assert [c["max_tokens"] for c in calls] == [16384, 128_000]


def test_a_failed_retry_reports_the_cut_off_reply(llm):
    pytest.importorskip("QuantLib")
    calls = llm([('{"status": "ok", "co', "length"), RuntimeError("ThrottlingException")])
    agent = _Agent()
    assert _extract(agent) is None
    assert [c["max_tokens"] for c in calls] == [16384, 128_000]
    kind, text = agent.notices[-1]
    assert kind == "failed" and "cut off at its output limit of 16,384 tokens" in text


def test_a_reply_that_finishes_is_not_retried(llm):
    pytest.importorskip("QuantLib")
    calls = llm([(json.dumps({"status": "ok", "code": "result = 1"}), "stop")])
    _extract(_Agent())
    assert len(calls) == 1


def test_a_reply_still_cut_off_says_so(llm):
    pytest.importorskip("QuantLib")
    calls = llm([('{"status": "ok", "co', "length")], info=_GPT_OSS)
    agent = _Agent()
    assert _extract(agent) is None
    assert len(calls) == 1  # 16,384 is already gpt-oss's limit
    kind, text = agent.notices[-1]
    assert kind == "failed" and "cut off at its output limit of 16,384 tokens" in text


def test_a_cut_off_chat_reply_gets_a_note_and_no_retry(llm, monkeypatch):
    calls: list[dict] = []

    def chunk(text, finish=None):
        delta = types.SimpleNamespace(content=text)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(delta=delta, finish_reason=finish)])

    async def acompletion(model, messages, **kwargs):
        calls.append(kwargs)

        async def stream():
            yield chunk("Black-Scholes assumes")
            yield chunk(" constant", "length")

        return stream()

    monkeypatch.setitem(
        sys.modules,
        "litellm",
        types.SimpleNamespace(acompletion=acompletion, get_model_info=_info(_CLAUDE), token_counter=lambda **k: 10),
    )
    agent = _Agent()

    async def consume(chunks):
        async for _ in chunks:
            pass

    agent.stream_message = consume
    asyncio.run(agent._run_llm_chat("explain Black-Scholes"))
    assert len(calls) == 1 and calls[0]["max_tokens"] == 16384
    assert "cut off at its output limit of 16,384 tokens" in agent.messages[-1]
    assert agent._history[-1]["content"] == "Black-Scholes assumes constant"


@pytest.mark.parametrize(
    ("model_kwargs", "sent"),
    [
        ({}, {"max_tokens": 4096}),
        ({"reasoning_effort": "high"}, {"reasoning_effort": "high", "max_tokens": 4096 + 4096}),
    ],
)
def test_the_run_or_not_question_is_a_short_call(llm, model_kwargs, sent):
    calls = llm([(json.dumps({"intent": "run", "changes": ""}), "stop")])
    agent = _Agent()
    agent.model_kwargs = model_kwargs
    agent._last_doc = {"backend": "quantlib", "name": "Date", "prompt": "a date"}
    assert asyncio.run(agent._classify_run_intent("run it"))["intent"] == "run"
    assert calls == [sent]
