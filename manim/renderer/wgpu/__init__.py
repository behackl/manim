"""The wgpu renderer: manim's frames drawn by the native renderer (``manim._native``).

Experimental. See :class:`.WgpuRenderer`.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .renderer import WgpuRenderer

__all__ = ["WgpuRenderer"]


def __getattr__(name: str) -> Any:
    if name != "WgpuRenderer":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    # Import on first use: the native extension is only needed to draw.
    from .renderer import WgpuRenderer

    value: Any = WgpuRenderer
    globals()[name] = value
    return value
