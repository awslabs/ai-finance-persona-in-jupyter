# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Clearer errors for model-generated code that fails.

Smaller models often write code that cannot work: a stray indent, or a call to
a library name that does not exist (`ql.LookbackOption`, `ql.TimeUnit.Years`).
Python reports only the first such problem, one run at a time, and says nothing
about what the right name is. When a run fails on a missing library name, every
unknown library name in the code is listed with the closest real ones, so the
fix that follows has something concrete to work from. Code that runs is never
held back: a name on a path that doesn't run (a fallback, an untaken branch)
does no harm.
"""

from __future__ import annotations

import ast
import difflib
import importlib.util
import re
import traceback
from typing import Any, Iterable, Optional

# The filename generated code is compiled under, so a traceback frame can be
# traced back to a line of the snippet.
SNIPPET_FILENAME = "<fintyche-snippet>"

_MAX_SUGGESTIONS = 4
_CAMEL_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")


class UnknownNameError(AttributeError):
    """Generated code refers to library names that do not exist."""


def _line(code: str, lineno: Optional[int]) -> str:
    lines = code.splitlines()
    if lineno is None or not 1 <= lineno <= len(lines):
        return ""
    return lines[lineno - 1].strip()


def _quote_line(e: SyntaxError, code: str) -> SyntaxError:
    """`e` with the offending line quoted. Python's own message gives only the
    line number ("unexpected indent (<string>, line 9)"), which a model has to
    count its way to."""
    if not e.lineno:
        return type(e)(e.msg)
    text = (e.text or _line(code, e.lineno)).rstrip("\n")
    return type(e)(f"{e.msg} at line {e.lineno}: {text!r}")


def parse_snippet(code: str) -> tuple[ast.Module, Any]:
    """Parse and compile `code` once, as `(tree, code_object)`, raising a
    SyntaxError that quotes the offending line."""
    try:
        tree = ast.parse(code, SNIPPET_FILENAME)
        return tree, compile(tree, SNIPPET_FILENAME, "exec")
    except SyntaxError as e:
        raise _quote_line(e, code) from None


def _tokens(name: str) -> set[str]:
    return {t.lower() for t in _CAMEL_RE.findall(name)}


def closest_names(missing: str, candidates: Iterable[str]) -> list[str]:
    """Real names most like `missing`: same name in another case first, then the
    names sharing most of its CamelCase words, then plain string similarity."""
    public = [c for c in candidates if not c.startswith("_")]
    exact = [c for c in public if c.lower() == missing.lower()]
    words = _tokens(missing)

    def score(c: str) -> tuple[float, float]:
        overlap = len(words & _tokens(c)) / len(words) if words else 0.0
        return overlap, difflib.SequenceMatcher(None, missing.lower(), c.lower()).ratio()

    scored = sorted(((score(c), c) for c in public if c not in exact), reverse=True)
    ranked = [c for (overlap, ratio), c in scored if overlap >= 0.5 or ratio >= 0.75]
    return (exact + ranked)[:_MAX_SUGGESTIONS]


def _attribute_chains(tree: ast.AST, aliases: tuple[str, ...]):
    """Yield `(node, ["ql", "TimeUnit", "Years"])` for each attribute chain read
    from one of `aliases`. Chains that pass through a call
    (`ql.Settings.instance().evaluationDate`) stop at the call: what follows is
    an attribute of a value."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or not isinstance(node.ctx, ast.Load):
            continue
        parts: list[str] = []
        cur: ast.AST = node
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name) and cur.id in aliases:
            yield node, [cur.id, *reversed(parts)]


def _rebound_names(tree: ast.AST, module_name: str) -> set[str]:
    """Names the snippet binds itself (assignment, loop or comprehension target,
    argument, def/class, `except ... as`, import). An alias bound like this may
    not be the library, so its names are not checked. `import QuantLib as ql`
    still binds the library, so it does not count."""
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if isinstance(node, ast.Import) and alias.name == module_name:
                    continue
                bound.add(alias.asname or alias.name.split(".")[0])
    return bound


def _is_unimported_submodule(obj: Any, name: str) -> bool:
    """Whether `name` is a real submodule of package `obj` that just isn't
    imported (e.g. `pypfopt.plotting` without matplotlib). Running the code
    gives the real reason; calling it a wrong name would not."""
    if not hasattr(obj, "__path__"):
        return False
    try:
        return importlib.util.find_spec(f"{obj.__name__}.{name}") is not None
    except (ImportError, ValueError):
        return False


def _unknown(tree: ast.AST, module: Any, aliases: tuple[str, ...]) -> dict[str, tuple[int, str]]:
    """`{"ql.Target": (line, message)}` for each library name in `tree` that
    `module` does not have, each message naming the closest real names."""
    rebound = _rebound_names(tree, getattr(module, "__name__", ""))
    aliases = tuple(a for a in aliases if a not in rebound)
    problems: dict[str, tuple[int, str]] = {}
    for node, chain in _attribute_chains(tree, aliases):
        obj: Any = module
        for i, part in enumerate(chain[1:], start=1):
            try:
                obj = getattr(obj, part)
                continue
            except AttributeError:
                pass
            except Exception:  # a property that raised: the name exists
                break
            path = ".".join(chain[: i + 1])
            if path in problems or _is_unimported_submodule(obj, part):
                break
            parent = ".".join(chain[:i])
            hints = [f"{parent}.{c}" for c in closest_names(part, dir(obj))]
            # QuantLib enums are flat module constants: `ql.TimeUnit.Years` is `ql.Years`.
            if i + 1 < len(chain) and hasattr(module, chain[i + 1]):
                hints.insert(0, f"{chain[0]}.{chain[i + 1]}")
            msg = f"`{path}` (line {node.lineno}) does not exist"
            if hints:
                msg += "; closest real names: " + ", ".join(f"`{h}`" for h in dict.fromkeys(hints))
            problems[path] = (node.lineno, msg)
            break
    return problems


def unknown_names(tree: ast.AST, module: Any, aliases: tuple[str, ...]) -> list[str]:
    """One line per library name in `tree` that `module` does not have, each with
    the closest real names, in line order. Empty if every name resolves. An
    alias the snippet rebinds (`def f(ql)`, `ql = 3`) is not the library, so
    its names are not checked."""
    return [msg for _, msg in sorted(_unknown(tree, module, aliases).values())]


def explain_missing_name(
    error: AttributeError, tree: ast.AST, module: Any, aliases: tuple[str, ...], label: str
) -> AttributeError:
    """The error to report for a run of `tree` that raised `error`: if it is
    a missing library name, an UnknownNameError listing every unknown library
    name in the code with the closest real ones; otherwise `error` itself."""
    problems = _unknown(tree, module, aliases)
    if not any(path.rsplit(".", 1)[-1] == error.name for path in problems):
        return error
    messages = [msg for _, msg in sorted(problems.values())]
    return UnknownNameError(
        f"{len(messages)} name(s) used in the code are not in {label}: "
        + "; ".join(messages)
        + ". Use only names that exist in the installed library."
    )


def failing_line(exc: BaseException, code: str) -> Optional[tuple[int, str]]:
    """The snippet line an exception was raised from, as `(lineno, text)`."""
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == SNIPPET_FILENAME]
    if not frames:
        return None
    lineno = frames[-1].lineno
    text = _line(code, lineno)
    return (lineno, text) if text else None
