"""The :class:`WgpuRenderer`: frames drawn by the native wgpu renderer."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from ..protocol import RenderConfig, RendererState
from . import wire
from .convert import Converter, NativeOptions, native_config
from .wire import PacketWriter

if TYPE_CHECKING:
    from manim.typing import RGBAPixelArray

    from ..snapshot import RNode

__all__ = ["WgpuRenderer"]


class _NativeFrame:
    """A frame the native renderer drew; it gives its pixels as it returned them.

    The native renderer's Python boundary reads every frame back today, so the
    pixels are already in memory; a frame handle on the native side would let
    frames that are only shown skip that.
    """

    __slots__ = ("_pixels",)

    def __init__(self, pixels: RGBAPixelArray) -> None:
        self._pixels = pixels

    @property
    def size(self) -> tuple[int, int]:
        height, width = self._pixels.shape[:2]
        return width, height

    def pixels(self) -> RGBAPixelArray:
        return self._pixels


class WgpuRenderer:
    """A renderer drawing with the native wgpu renderer (``manim._native``).

    Experimental. It draws paths, meshes, point clouds, camera views and mobjects
    fixed in the frame; images, color fields, camera background images, density
    point clouds and mobjects with a fixed orientation raise
    :class:`~manim.renderer.protocol.CapabilityError`. Made by the
    :class:`~manim.renderer.backends.Wgpu` factory.

    Parameters
    ----------
    options
        The native renderer's options (GPU, samples, tone mapping, shadows); see
        :class:`~manim.renderer.wgpu.convert.NativeOptions`.
    """

    def __init__(
        self, options: NativeOptions | None = None, transport: str | None = None
    ) -> None:
        self.options = NativeOptions() if options is None else options
        #: ``"objects"``: render objects handed over; ``"packets"``: the tree
        #: written as bytes (:mod:`.wire`) and read by the native side
        #: (prototype; ``MANIM_WGPU_TRANSPORT`` sets the default).
        self.transport = transport or os.environ.get("MANIM_WGPU_TRANSPORT", "objects")
        self._native: Any = None
        self._writer = PacketWriter()
        self._converter = self._new_converter()
        #: The size of the last packet, in bytes (``"packets"`` only).
        self.last_packet_size = 0
        self._state = RendererState.UNOPENED

    @property
    def state(self) -> RendererState:
        """Where the renderer is in its life (read-only)."""
        return self._state

    def render(self, nodes: Sequence[RNode], config: RenderConfig, /) -> _NativeFrame:
        """Draw ``nodes`` as ``config`` sets them up; return the frame."""
        if not self._state.accepts_work:
            raise RuntimeError(f"The wgpu renderer is {self._state.value}.")
        if self._native is None:
            import manim._native

            self._native = manim._native.WgpuRenderer()
            self._state = RendererState.OPEN
        root, view_shapes = self._converter.root(nodes, config)
        native = native_config(config, self.options, view_shapes)
        if self.transport == "packets":
            packet = self._writer.packet(root, native, self._converter.overlay)
            self.last_packet_size = len(packet)
            pixels = self._native.render_packet(packet)
        else:
            pixels = self._native.render(root, native, self._converter.overlay)
        return _NativeFrame(np.asarray(pixels))

    def _new_converter(self) -> Converter:
        if self.transport == "packets":
            return Converter(wire)
        if self.transport != "objects":
            raise ValueError(f"unknown transport {self.transport!r}")
        import manim._native

        return Converter(manim._native)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the native renderer; the renderer does not draw afterwards."""
        if self._state is RendererState.CLOSED:
            return
        self._native = None
        self._writer = PacketWriter()
        self._converter = self._new_converter()
        self._state = RendererState.CLOSED
