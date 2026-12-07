"""Image effects of the native renderer: what its compositor runs on a frame
(``native/src/composite/effects``), in chain order.

Effects run on the lit 3D layer in linear HDR before tone mapping
(:class:`Bloom`, :class:`ShaderEffect` with ``stage="lit"``), or on the
composited frame in linear light (:class:`ShaderEffect` with
``stage="frame"``). Flat shapes are not lit, so only lit 3D objects bloom;
an emissive material brighter than ``threshold`` glows.

They are options of the renderer (:attr:`.NativeOptions.effects`)::

    from manim.renderer.backends import Wgpu
    from manim.renderer.wgpu.convert import NativeOptions
    from manim.renderer.wgpu.effects import Bloom


    class Glowing(Scene):
        def __init__(self, **kwargs):
            options = NativeOptions(effects=(Bloom(threshold=0.5, intensity=1.0),))
            super().__init__(renderer=Wgpu(options), **kwargs)
"""

from __future__ import annotations

import dataclasses
from typing import Literal

__all__ = ["Bloom", "Effect", "ShaderEffect"]


class Effect:
    """Base class of the image effects."""

    __slots__ = ()

    def native(self) -> tuple:
        """The effect as the native renderer reads it: a plain tuple."""
        raise NotImplementedError


@dataclasses.dataclass(frozen=True, slots=True)
class Bloom(Effect):
    """Glow around bright lit pixels: HDR radiance above ``threshold`` spreads
    into a soft halo (a downsample/upsample mip chain, see bloom.wgsl).

    ``knee`` softens the threshold so the glow fades in, ``intensity`` scales
    the glow, ``radius`` widens the filter and ``levels`` is the number of mip
    levels the glow spreads over: each one doubles its reach, so a frame twice
    as large needs one level more for a halo of the same apparent size.
    """

    threshold: float = 1.0
    knee: float = 0.5
    intensity: float = 0.1
    radius: float = 1.0
    levels: int = 6

    def __post_init__(self) -> None:
        if self.levels < 1:
            raise ValueError("bloom needs at least one level")

    def native(self) -> tuple:
        return (
            "bloom",
            float(self.threshold),
            float(self.knee),
            float(self.intensity),
            float(self.radius),
            int(self.levels),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class ShaderEffect(Effect):
    """A WGSL effect run once per pixel.

    ``code`` defines ``fn effect(uv: vec2<f32>, pixel: vec2<i32>) -> vec4<f32>``
    and can read ``source`` (the input texture), ``source_sampler``, ``frame``
    (camera, viewport and time, see frame.wgsl) and ``value(i)``, which returns
    ``values[i]``. ``stage="lit"`` runs on the lit 3D layer in linear HDR
    (premultiplied by coverage); ``stage="frame"`` on the composited frame in
    linear light (premultiplied alpha). A vignette::

        ShaderEffect(
            '''
            fn effect(uv: vec2<f32>, pixel: vec2<i32>) -> vec4<f32> {
                let color = textureLoad(source, pixel, 0);
                let fade = 1.0 - value(0u) * dot(uv - 0.5, uv - 0.5);
                return vec4<f32>(color.rgb * fade, color.a);
            }
        ''',
            values=(1.5,),
        )
    """

    code: str
    stage: Literal["lit", "frame"] = "frame"
    values: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.stage not in ("lit", "frame"):
            raise ValueError(f"unknown stage {self.stage!r}; use 'lit' or 'frame'")
        if len(self.values) > 16:
            raise ValueError("a shader effect takes at most 16 values")

    def native(self) -> tuple:
        return ("shader", self.code, self.stage, [float(v) for v in self.values])
