"""Completions for the playground's editor, by Jedi.

``complete(code, line, column)`` and ``signature(code, line, column)`` take the
editor's text and cursor (line 1-based, column 0-based, as Jedi counts) and
return plain lists and dicts for JavaScript.

``mob.animate.`` completes with the methods of ``mob``: ``.animate`` returns an
animation builder whose ``__getattr__`` forwards to the mobject, which Jedi
cannot see.
"""

from __future__ import annotations

import re
from typing import Any

import jedi

__all__ = ["complete", "signature", "warm_up"]

_ANIMATE = re.compile(r"\.animate((?:\.\w+\([^()]*\))*)\.(\w*)$")


def complete(code: str, line: int, column: int) -> list[dict[str, Any]]:
    """The completions at the cursor: name, kind, and the first line of the doc.
    All of them (a mobject has a few hundred members): the editor filters the list
    as one types on, so a cut-off list would miss names further down.
    """
    code, column = _as_mobject(code, line, column)
    found = jedi.Script(code).complete(line, column)
    if not found:
        found = _from_constructor(code, line, column)
    return [
        {"label": c.name, "type": c.type, "detail": _first_line(c)}
        for c in found
        if not c.name.startswith("__")
    ]


def signature(code: str, line: int, column: int) -> str | None:
    """The signature of the call the cursor is in, or ``None``."""
    found = jedi.Script(code).get_signatures(line, column)
    return found[0].to_string() if found else None


def warm_up() -> None:
    """Index manim once, so that the first completion in the editor is quick."""
    complete("from manim import *\nSquare().", 2, 9)


def _as_mobject(code: str, line: int, column: int) -> tuple[str, int]:
    """``code`` and the cursor column with ``.animate`` (and its chained calls)
    dropped before the cursor, so that Jedi completes with the mobject's
    methods: ``sq.animate.shift(UP).set_f`` completes as ``sq.set_f``.
    """
    lines = code.split("\n")
    text = lines[line - 1]
    match = _ANIMATE.search(text[:column])
    if match is None:
        return code, column
    head = text[: match.start()] + "." + match.group(2)
    lines[line - 1] = head + text[column:]
    return "\n".join(lines), len(head)


#: ``name.word`` before the cursor, and ``Name(`` at the start of an expression.
_ATTRIBUTE = re.compile(r"(\w+)\.(\w*)$")
_CONSTRUCTOR = re.compile(r"=\s*([A-Z]\w*)\(")


def _from_constructor(code: str, line: int, column: int) -> list[Any]:
    """Completions after ``name.`` when Jedi infers nothing for ``name``: as for
    an instance of the class the assignment of ``name`` starts with. Jedi does
    not follow ``-> Self`` through ``super()`` calls, so ``sq =
    Square().set_fill(RED)`` leaves ``sq`` without a type; it is a ``Square``.
    """
    lines = code.split("\n")
    match = _ATTRIBUTE.search(lines[line - 1][:column])
    if match is None:
        return []
    names = jedi.Script(code).goto(line, match.start(1) + 1)
    for name in names:
        if name.type != "statement" or name.line is None:
            continue
        found = _CONSTRUCTOR.search(name.get_line_code())
        if found is None:
            continue
        probe = f"{found.group(1)}().{match.group(2)}"
        lines[line - 1] = lines[line - 1][: match.start(1)] + probe
        return jedi.Script("\n".join(lines[:line])).complete(
            line, match.start(1) + len(probe)
        )
    return []


def _first_line(completion: Any) -> str:
    try:
        doc = completion.docstring(raw=True)
    except Exception:  # Jedi can fail on odd objects; a completion without doc
        return ""
    return doc.strip().split("\n", 1)[0][:120] if doc else ""
