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


def install_math(tex_to_svg: object, scale: float = 1 / 100.5) -> None:
    """``MathTex`` and ``Tex`` typeset by MathJax instead of LaTeX.

    ``tex_to_svg(tex, display)`` returns MathJax's SVG for ``tex`` (in a page,
    JavaScript's ``MathJax.tex2svg``). The groups ``MathTex`` marks for its
    parts (``\\special{dvisvgm:raw <g id=...>}``) become ``\\cssId{...}{...}``,
    which MathJax writes as ``<g id=...>``, so parts, ``tex_to_color_map`` and
    ``TransformMatchingTex`` work as with LaTeX. ``scale`` turns MathJax's
    units (1000 per em) into the points of dvisvgm's SVGs, which manim sizes
    ``MathTex`` from (measured: within 1% for most expressions).
    """
    import hashlib
    import re
    from pathlib import Path

    from manim import config
    import manim.mobject.text.tex_mobject as tex_mobject
    import manim.utils.tex_file_writing as tex_file_writing

    open_group = re.compile(r"\\special\{dvisvgm:raw <g id='([^']+)'>\}")
    close_group = re.compile(r"\\special\{dvisvgm:raw </g>\}")
    view_box = re.compile(r'viewBox="([-\d.]+) ([-\d.]+) ([-\d.]+) ([-\d.]+)"')

    def tex_to_svg_file(
        expression: str, environment: str | None = None, tex_template: object = None
    ) -> Path:
        # ``{}`` after the id: MathJax keeps only the inner id of a \cssId
        # whose whole content is another \cssId (a part made of one isolated
        # substring).
        tex = close_group.sub("}", open_group.sub(r"\\cssId{\1}{{}", expression))
        if environment in (None, "center"):
            # Tex: text with $...$ math (MathJax's textmacros).
            tex = rf"\text{{{tex}}}"
        else:
            tex = rf"\begin{{{environment}}}{tex}\end{{{environment}}}"
        directory = Path(config.get_dir("tex_dir"))
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (hashlib.sha256(tex.encode()).hexdigest()[:16] + ".svg")
        if path.exists():
            return path
        svg = str(tex_to_svg(tex, True))
        if "merror" in svg or "data-mjx-error" in svg:
            message = re.search(r'data-mjx-error="([^"]*)"', svg)
            raise ValueError(
                "MathJax could not typeset "
                f"{expression!r}: {message.group(1) if message else 'error'}"
            )
        # Empty <text> elements MathJax adds for alignment, and its size in ex:
        # manim sizes the result from the viewBox in em units.
        svg = re.sub(r"<text[^>]*>\s*</text>", "", svg)
        box = view_box.search(svg)
        if box is not None:
            x, y, width, height = (float(box.group(i)) * scale for i in range(1, 5))
            svg = view_box.sub(f'viewBox="{x} {y} {width} {height}"', svg, count=1)
            svg = re.sub(r' (width|height)="[^"]*ex"', "", svg, count=2)
            head = svg.index(">", svg.index("<svg")) + 1
            svg = f'{svg[:head]}<g transform="scale({scale})">{svg[head:]}'
            svg = svg.replace("</svg>", "</g></svg>")
        if "xmlns=" not in svg[:200]:
            svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
        path.write_text(svg)
        return path

    tex_file_writing.tex_to_svg_file = tex_to_svg_file
    tex_mobject.tex_to_svg_file = tex_to_svg_file
