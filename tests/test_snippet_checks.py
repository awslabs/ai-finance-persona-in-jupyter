# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Tests for the errors reported for generated code, and the auto-mode fix loop.

Syntax errors quote the bad line, and a run that fails on a missing library
name reports every unknown library name at once with the closest real names. A constructor error gets every overload and how to build its argument
types. In auto mode, failed code is fixed and re-run without waiting for the user.
"""

from __future__ import annotations

import asyncio
import json
import sys
import types

import pytest

from jupyter_ai_fintyche import core, persona as p
from jupyter_ai_fintyche import snippet_checks

ql = pytest.importorskip("QuantLib", reason="QuantLib is not installed")
from jupyter_ai_fintyche import quantlib_tools  # noqa: E402

EUROPEAN = """
today = ql.Date(3, 12, 2026)
ql.Settings.instance().evaluationDate = today
maturity = today + ql.Period(1, ql.Years)
spot = ql.QuoteHandle(ql.SimpleQuote(100.0))
rate = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.05, ql.Actual365Fixed()))
div = ql.YieldTermStructureHandle(ql.FlatForward(today, 0.02, ql.Actual365Fixed()))
vol = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.TARGET(), 0.25, ql.Actual365Fixed()))
process = ql.BlackScholesMertonProcess(spot, div, rate, vol)
option = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call, 105.0), ql.EuropeanExercise(maturity))
option.setPricingEngine(ql.AnalyticEuropeanEngine(process))
result = option.NPV()
"""


def test_valid_snippet_runs_unchanged() -> None:
    result, _ = quantlib_tools.run_snippet(EUROPEAN)
    assert result == pytest.approx(8.9412, abs=1e-3)


def test_unknown_names_are_all_reported_with_closest_real_names() -> None:
    code = "cal = ql.Target()\nt = ql.TimeUnit.Years\ne = ql.BaroneAdesiWhaleyEngine\nresult = 1\n"
    with pytest.raises(snippet_checks.UnknownNameError) as err:
        quantlib_tools.run_snippet(code)
    msg = str(err.value)
    assert "3 name(s)" in msg
    assert "`ql.Target` (line 1)" in msg and "`ql.TARGET`" in msg
    assert "`ql.TimeUnit` (line 2)" in msg and "`ql.Years`" in msg
    assert "`ql.BaroneAdesiWhaleyApproximationEngine`" in msg


@pytest.mark.parametrize(
    "code",
    [
        # Names on paths that don't run do no harm, so the code runs as before.
        "try:\n    e = ql.AnalyticEuropeanEngine\nexcept Exception:\n    e = ql.NoSuchEngine\nresult = 1\n",
        "e = 2 or ql.NoSuchThing\nresult = e\n",
        "if False:\n    e = ql.NoSuchThing\nresult = 3\n",
        "def unused():\n    return ql.NoSuchThing\nresult = 4\n",
    ],
)
def test_code_that_runs_is_not_held_back_by_unknown_names(code: str) -> None:
    result, _ = quantlib_tools.run_snippet(code)
    assert result in (1, 2, 3, 4)


def test_other_attribute_errors_are_left_as_they_are() -> None:
    code = "if False:\n    y = ql.NoSuchThing\nx = 1\nresult = x.nope\n"
    with pytest.raises(AttributeError) as err:
        quantlib_tools.run_snippet(code)
    assert not isinstance(err.value, snippet_checks.UnknownNameError)
    assert snippet_checks.failing_line(err.value, code) == (4, "result = x.nope")


@pytest.mark.parametrize(
    "code",
    [
        # `ql` is not the library here
        "def f(ql):\n    return ql.real\n",
        "x = [ql.imag for ql in [1, 2]]\n",
        "ql = 3\nx = ql.real\n",
    ],
)
def test_a_rebound_alias_is_not_checked(code: str) -> None:
    import ast

    assert snippet_checks.unknown_names(ast.parse(code), ql, ("ql", "QuantLib")) == []


def test_importing_the_library_under_its_alias_still_checks_names() -> None:
    import ast

    tree = ast.parse("import QuantLib as ql\nx = ql.Target()\n")
    assert "`ql.TARGET`" in snippet_checks.unknown_names(tree, ql, ("ql",))[0]


def test_unimported_submodule_is_not_called_a_wrong_name() -> None:
    import ast
    import email

    # `email.mime` is a real subpackage that `import email` does not load.
    tree = ast.parse("x = email.mime\ny = email.nosuchthing\n")
    problems = snippet_checks.unknown_names(tree, email, ("email",))
    assert len(problems) == 1 and "`email.nosuchthing`" in problems[0]


def test_syntax_error_without_a_line_number_has_no_line_note() -> None:
    with pytest.raises(SyntaxError) as err:
        snippet_checks.parse_snippet("x = 1\0\n")
    assert "line None" not in str(err.value)


def test_syntax_warnings_are_reported_once() -> None:
    import warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        snippet_checks.parse_snippet('x = "\\d"\nresult = 1\n')
    assert len([w for w in caught if issubclass(w.category, SyntaxWarning)]) == 1


def test_syntax_error_quotes_the_line() -> None:
    with pytest.raises(IndentationError, match=r"unexpected indent at line 2: ' *b = 2'"):
        quantlib_tools.run_snippet("a = 1\n  b = 2\nresult = a\n")


def test_pyportfolioopt_unknown_name() -> None:
    pytest.importorskip("pypfopt", reason="PyPortfolioOpt is not installed")
    from jupyter_ai_fintyche import pyportfolioopt_tools

    with pytest.raises(snippet_checks.UnknownNameError, match="EfficientFrontier"):
        pyportfolioopt_tools.run_snippet("result = pypfopt.EfficientFrontiers\n")


def test_failing_line_names_the_line_that_raised() -> None:
    code = "a = 1\nb = ql.Date(40, 13, 2026)\nresult = b\n"
    with pytest.raises(Exception) as err:
        quantlib_tools.run_snippet(code)
    assert snippet_checks.failing_line(err.value, code) == (2, "b = ql.Date(40, 13, 2026)")


def test_signature_help_lists_overloads_and_how_to_build_arguments() -> None:
    calls, hints = quantlib_tools.signature_help("DiscreteAveragingAsianOption")
    assert len(calls) >= 2
    assert all(c.startswith("ql.DiscreteAveragingAsianOption(") for c in calls)
    text = "\n".join(hints)
    assert "Average::Type: ql.Average.Geometric" in text
    assert "DateVector: a Python list of ql.Date" in text
    assert quantlib_tools.signature_help("NoSuchThing") == ([], [])


def test_type_hint_expressions_are_real_quantlib() -> None:
    eval_date, maturity_date = ql.Date(3, 12, 2026), ql.Date(3, 6, 2027)
    spot, rate, vol, strike = 100.0, 0.05, 0.2, 100.0  # noqa: F841 - read by eval
    exprs = [
        "ql.QuoteHandle(ql.SimpleQuote(spot))",
        "ql.YieldTermStructureHandle(ql.FlatForward(eval_date, rate, ql.Actual365Fixed()))",
        "ql.BlackVolTermStructureHandle(ql.BlackConstantVol(eval_date, ql.NullCalendar(), vol, ql.Actual365Fixed()))",
        "ql.PlainVanillaPayoff(ql.Option.Call, strike)",
        "ql.EuropeanExercise(maturity_date)",
        "ql.AmericanExercise(eval_date, maturity_date)",
        "ql.UnitedStates(ql.UnitedStates.NYSE)",
        "ql.Thirty360(ql.Thirty360.BondBasis)",
    ]
    hints = "\n".join(how for _, _, how in quantlib_tools._TYPE_HINTS)
    for expr in exprs:
        assert expr in hints
        eval(expr)  # noqa: S307 - fixed test expressions


def test_error_signatures_from_swig_and_python_constructor_errors() -> None:
    backend = p._BACKENDS["quantlib"]
    swig = "TypeError: in method 'new_BarrierOption', argument 3 of type 'Real'"
    assert any(ln.startswith("ql.BarrierOption(Barrier::Type") for ln in core._error_signatures(backend, swig))
    py = "TypeError: UnitedStates.__init__() missing 1 required positional argument: 'm'"
    assert any("ql.UnitedStates.NYSE" in ln for ln in core._error_signatures(backend, py))
    quoted = "ValueError: bad\n(raised at line 4: `vol = ql.BlackConstantVol(today, 0.2)`)"
    assert any(ln.startswith("ql.BlackConstantVol(") for ln in core._error_signatures(backend, quoted))


def test_error_signatures_put_one_hints_block_after_all_overloads() -> None:
    backend = p._BACKENDS["quantlib"]
    error = (
        "TypeError: bad\n(raised at line 3: `x = ql.VanillaOption(ql.BlackScholesMertonProcess(), "
        "ql.BlackConstantVol())`)"
    )
    lines = core._error_signatures(backend, error)
    header = lines.index(core._HINTS_HEADER)
    assert lines.count(core._HINTS_HEADER) == 1
    assert all(ln.startswith("  ") for ln in lines[header + 1 :])
    assert any(ln.startswith("ql.BlackConstantVol(") for ln in lines[:header])
    # hints shared by several classes appear once, and are not trimmed away
    hints = lines[header + 1 :]
    assert len(hints) == len(set(hints)) and any("QuoteHandle" in h for h in hints)


def test_restore_after_restart_pins_the_failed_code_and_its_error() -> None:
    """The posted error spans lines ("raised at line N"); restore must still
    find the failed run, not the successful one before it."""
    agent = _RealAgent()
    backend = p._BACKENDS["quantlib"]
    agent._execute_snippet(backend, "Date", "result = ql.Date(1, 1, 2027)", "a date")
    failing = "x = 1\nresult = ql.Date(40, 13, 2026)"
    error = agent._execute_snippet(backend, "Date", failing, "a bad date")
    assert "\n(raised at line 2:" in error
    turns = []
    for text in agent.messages:
        turns += [{"role": "user", "content": "run it"}, {"role": "assistant", "content": text}]
    agent._pinned = None
    agent._restore_last_run(turns)
    assert agent._pinned["code"] == failing
    assert agent._pinned["error"] == error


# ---------------------------------------------------------------------------
# Auto-mode fix loop
# ---------------------------------------------------------------------------


class _Agent(p.FinTychePersona):
    def __init__(self, replies: list[str], mode: str):
        self.replies = list(replies)
        self.requests: list[list[dict]] = []
        self.messages: list[str] = []
        self.ran: list[str] = []
        self.errors: list[str] = []
        self._init_state(mode)

    def send_message(self, body: str) -> None:
        self.messages.append(body)

    def set_status(self, status: str = "") -> None:
        pass

    def clear_status(self) -> None:
        pass

    def _resolve_model(self):
        return "fake-model", {}

    def _execute_snippet(self, backend, name, code, prompt_text="", note=""):
        self.ran.append(code)
        if note:
            self.messages.append(note)
        return self.errors.pop(0) if self.errors else None


class _RealAgent(p.FinTychePersona):
    """Runs snippets for real."""

    def __init__(self, mode: str = p._MODE_AUTO):
        self.messages: list[str] = []
        self._init_state(mode)

    def send_message(self, body: str) -> None:
        self.messages.append(body)


@pytest.fixture
def agent_with(monkeypatch: pytest.MonkeyPatch):
    def make(replies: list[str], mode: str = p._MODE_AUTO) -> _Agent:
        agent = _Agent(replies, mode)

        async def acompletion(model, messages, **kwargs):
            agent.requests.append(list(messages))
            message = types.SimpleNamespace(content=agent.replies.pop(0))
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

        monkeypatch.setitem(sys.modules, "litellm", types.SimpleNamespace(acompletion=acompletion))
        return agent

    return make


def _ok(code: str, **extra: str) -> str:
    return json.dumps({"status": "ok", "code": code, **extra})


def _run(agent: _Agent, backend_key: str = "quantlib", name: str = "VanillaOption") -> None:
    backend = p._BACKENDS[backend_key]
    asyncio.run(agent._extract_and_dispatch(backend, "run", name, "price a call"))


def test_auto_mode_fixes_and_reruns_until_it_works(agent_with) -> None:
    agent = agent_with([_ok("a"), _ok("b", changes="Used ql.TARGET."), _ok("c")])
    agent.errors = ["UnknownNameError: `ql.Target` does not exist", "TypeError: x"]
    _run(agent)
    assert agent.ran == ["a", "b", "c"]
    assert agent._pinned["error"] is None
    assert "**Automatic fix 1 of 2:** Used ql.TARGET." in agent.messages
    # The fix sees the failed code and its error, as a user-requested fix would.
    assert "ql.Target" in agent.requests[1][-1]["content"]


def test_auto_fix_gives_up_after_the_limit(agent_with) -> None:
    agent = agent_with([_ok("a"), _ok("b"), _ok("c")])
    agent.errors = ["TypeError: 1", "TypeError: 2", "TypeError: 3"]
    _run(agent)
    assert agent.ran == ["a", "b", "c"]
    assert agent._pinned["error"] == "TypeError: 3"


def test_auto_fix_limit_comes_from_the_environment(agent_with, monkeypatch) -> None:
    monkeypatch.setenv("FINTYCHE_MAX_AUTO_FIXES", "0")
    agent = agent_with([_ok("a")])
    agent.errors = ["TypeError: 1"]
    _run(agent)
    assert agent.ran == ["a"]


def test_ask_mode_never_runs_an_unseen_fix(agent_with) -> None:
    agent = agent_with([_ok("a")], mode=p._MODE_ASK)
    agent.errors = ["TypeError: 1"]
    _run(agent)
    assert agent.ran == ["a"]
    assert len(agent.requests) == 1


def test_missing_library_is_not_retried(agent_with) -> None:
    agent = agent_with([_ok("a")])
    agent.errors = ["QuantLibUnavailable: QuantLib is not installed."]
    _run(agent)
    assert agent.ran == ["a"]


def test_giving_up_says_so(agent_with) -> None:
    agent = agent_with([_ok("a"), _ok("b"), _ok("c")])
    agent.errors = ["TypeError: 1", "TypeError: 2", "TypeError: 3"]
    _run(agent)
    assert "Stopped after 2 automatic fixes" in agent.messages[-1]


def test_no_give_up_message_when_a_fix_works(agent_with) -> None:
    agent = agent_with([_ok("a"), _ok("b")])
    agent.errors = ["TypeError: 1"]
    _run(agent)
    assert not any("Stopped after" in m for m in agent.messages)


def test_manual_mode_never_runs_a_fix(agent_with) -> None:
    agent = agent_with([_ok("a")], mode=p._MODE_MANUAL)
    agent.errors = ["TypeError: 1"]
    _run(agent)
    assert agent.ran == ["a"] and len(agent.requests) == 1


def test_missing_pyportfolioopt_is_not_retried(agent_with) -> None:
    pytest.importorskip("pypfopt", reason="PyPortfolioOpt is not installed")
    agent = agent_with([_ok("a")])
    agent.errors = ["PyPortfolioOptUnavailable: PyPortfolioOpt is not installed."]
    _run(agent, "pyportpf", "EfficientFrontier")
    assert agent.ran == ["a"] and len(agent.requests) == 1


def test_unreadable_fix_stops_quietly(agent_with) -> None:
    agent = agent_with([_ok("a"), "not json"])
    agent.errors = ["TypeError: 1"]
    _run(agent)
    assert agent.ran == ["a"]
    assert agent._pinned["error"] == "TypeError: 1"


def test_fix_that_needs_the_user_asks_them(agent_with) -> None:
    question = "Which maturity should I use?"
    agent = agent_with([_ok("a"), json.dumps({"status": "missing", "question": question})])
    agent.errors = ["TypeError: 1"]
    _run(agent)
    assert agent.ran == ["a"]
    assert agent.messages[-1] == question
    assert agent._pending_run["name"] == "VanillaOption"


def test_fix_that_changes_nothing_is_not_rerun(agent_with) -> None:
    agent = agent_with([_ok("a"), _ok("a ")])
    agent.errors = ["TypeError: 1"]
    _run(agent)
    assert agent.ran == ["a"]
    assert "same code" in agent.messages[-1]


def test_timeout_is_not_retried(agent_with) -> None:
    agent = agent_with([_ok("a")])
    agent.errors = ["TimeoutError: This took longer than 600 seconds, so FinTyche stopped waiting for it."]
    _run(agent)
    assert agent.ran == ["a"] and len(agent.requests) == 1
