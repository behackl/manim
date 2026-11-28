"""Stand-ins for the modules Pyodide has no build of, installed before
``import manim``: imports succeed, and using one says what is missing.

- ``quaternion``: a pure-numpy replacement (quaternion.py next to this file).
- ``av``, ``cairo``, ``manimpango``, ``pathops``, ``mapbox_earcut``,
  ``moderngl``, ``watchdog``, ``screeninfo``: placeholders; calling into them
  raises ``NotImplementedError`` (no video files, Cairo, Pango text, boolean
  operations, OpenGL or file watching in the browser).
- ``srt``: a minimal ``Subtitle`` (the run loop makes them for captions).
"""

from __future__ import annotations

import sys
import types

_MISSING = {
    "av": "video files",
    "cairo": "the Cairo renderer",
    "manimpango": "Text through Pango (use the browser's Text)",
    "pathops": "boolean operations (Union, Difference, ...)",
    "mapbox_earcut": "earcut triangulation",
    "moderngl": "the OpenGL renderer",
    "moderngl_window": "the OpenGL renderer",
    "watchdog": "file watching",
    "watchdog.events": "file watching",
    "watchdog.observers": "file watching",
    "screeninfo": "screen information",
}


class _Unavailable:
    """Anything inside a missing module: attributes go on (``av.container.X``),
    subclassing and type hints work, and calling or using it raises.
    """

    def __init__(self, path: str, what: str) -> None:
        self._path, self._what = path, what

    def __getattr__(self, attribute: str) -> _Unavailable:
        if attribute.startswith("__"):
            raise AttributeError(attribute)
        return _Unavailable(f"{self._path}.{attribute}", self._what)

    def __call__(self, *args: object, **kwargs: object) -> object:
        raise NotImplementedError(
            f"{self._what} ({self._path}) is not available in the browser"
        )

    def __getitem__(self, item: object) -> _Unavailable:
        return self

    def __or__(self, other: object) -> object:
        return self

    __ror__ = __or__

    def __mro_entries__(self, bases: tuple) -> tuple:
        # ``class X(missing.Base)``: a plain base class.
        return (object,)


class _Missing(types.ModuleType):
    def __init__(self, name: str, what: str) -> None:
        super().__init__(name)
        self.__what = what
        self.__path__: list[str] = []

    def __getattr__(self, attribute: str) -> object:
        if attribute.startswith("__"):
            raise AttributeError(attribute)
        return _Unavailable(f"{self.__name__}.{attribute}", self.__what)


def install() -> None:
    for name, what in _MISSING.items():
        sys.modules.setdefault(name, _Missing(name, what))
    srt = types.ModuleType("srt")

    class Subtitle:
        def __init__(self, index: int, start: object, end: object, content: str) -> None:
            self.index, self.start, self.end, self.content = index, start, end, content

    srt.Subtitle = Subtitle  # type: ignore[attr-defined]
    srt.compose = lambda subtitles: ""  # type: ignore[attr-defined]
    sys.modules.setdefault("srt", srt)


def install_text(font_files: list[str], family: str = "Inter") -> list[str]:
    """``Text`` laid out by manim-text (Rust: Parley and skrifa) from the given
    font files; ``manim.Text`` and ``from manim import *`` get it. Returns the
    registered families.
    """
    import manim
    import manim.mobject.text.text_mobject as text_mobject
    from manim_text import mobject

    families: list[str] = []
    for path in font_files:
        families += mobject.register_font(path)
    mobject.DEFAULT_FONT = family
    manim.Text = text_mobject.Text = mobject.Text  # type: ignore[attr-defined]
    return sorted(set(families))
