"""manim in a browser: scenes rendered as packets for the WebAssembly player.

``run(code, scene_name, sink)`` executes ``code``, renders the scene with a
renderer that writes each frame as a render packet (``manim.renderer.wgpu.wire``)
and passes it to ``sink(packet_bytes, frame_time)``: JavaScript keeps them and
plays them on the canvas.

The scene renders with ``dry_run`` output (no video file, no av), and a listener
asks for every frame of every play, so the renderer is called once per frame.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from manim import config, tempconfig
from manim._run.loop import _RunListener
from manim.renderer.protocol import (
    PreviewRequest,
    RendererCapabilities,
    RendererState,
)
from manim.renderer.wgpu import wire
from manim.renderer.wgpu.convert import Converter, NativeOptions, native_config

__all__ = ["run"]


class _NoPixels:
    """A frame drawn on the canvas, not here: it has no pixels to read."""

    def __init__(self, size: tuple[int, int]) -> None:
        self.size = size

    def pixels(self) -> Any:
        width, height = self.size
        return np.zeros((height, width, 4), dtype=np.uint8)


class PacketRenderer:
    """A renderer whose frames go to ``sink`` as render packets."""

    def __init__(self, sink: Callable[[bytes], None], options: NativeOptions) -> None:
        self.sink = sink
        self.options = options
        self._converter = Converter(wire)
        self._writer = wire.PacketWriter()
        self._state = RendererState.OPEN
        self.frames = 0
        self.bytes = 0

    @property
    def state(self) -> RendererState:
        return self._state

    def render(self, nodes: Any, render_config: Any, /) -> _NoPixels:
        root, shapes = self._converter.root(nodes, render_config)
        packet = self._writer.packet(
            root,
            native_config(render_config, self.options, shapes),
            self._converter.overlay,
        )
        self.sink(packet)
        self.frames += 1
        self.bytes += len(packet)
        return _NoPixels((render_config.pixel_width, render_config.pixel_height))

    def close(self) -> None:
        self._state = RendererState.CLOSED


@dataclass(frozen=True, eq=False)
class Packets:
    """The renderer factory of :class:`PacketRenderer`."""

    sink: Callable[[bytes], None]
    options: NativeOptions = NativeOptions(msaa_samples=4)

    @property
    def name(self) -> str:
        return "wgpu-web"

    @property
    def capabilities(self) -> RendererCapabilities:
        return RendererCapabilities(live_preview=False)

    @property
    def cache_identity(self) -> Mapping[str, Any]:
        return {}

    def create(self, preview: PreviewRequest | None = None) -> PacketRenderer:
        return PacketRenderer(self.sink, self.options)


class _EveryFrame(_RunListener):
    """Asks for every frame of every play, so the renderer draws each one."""

    def frame(self, frame: Any) -> None:
        frame.drawn()


def run(
    code: str,
    scene_name: str | None,
    sink: Callable[[bytes], None],
    width: int = 960,
    height: int = 540,
    frame_rate: int = 30,
) -> dict[str, Any]:
    """Render the scene ``scene_name`` (the last one if None) of ``code``;
    every frame's packet goes to ``sink``. Returns a summary, or the error.
    """
    from manim import Scene

    started = time.perf_counter()
    try:
        namespace: dict[str, Any] = {"__name__": "__scene__"}
        exec(compile(code, "<scene>", "exec"), namespace)
        scenes = [
            value
            for value in namespace.values()
            if isinstance(value, type)
            and issubclass(value, Scene)
            and value.__module__ == "__scene__"
        ]
        if not scenes:
            return {"error": "No Scene subclass found in the code."}
        chosen = scenes[-1] if scene_name is None else namespace[scene_name]
        factory = Packets(sink)
        with tempconfig(
            {
                "pixel_width": width,
                "pixel_height": height,
                "frame_rate": frame_rate,
                "dry_run": True,
                "disable_caching": True,
                "media_dir": "/tmp/media",
                "progress_bar": "none",
                "verbosity": "WARNING",
            }
        ):
            scene = chosen(renderer=factory)
            scene._get_manager()._add_listener(_EveryFrame())
            scene.render()
            renderer = scene.renderer
        return {
            "scene": chosen.__name__,
            "frames": renderer.frames,
            "bytes": renderer.bytes,
            "seconds": time.perf_counter() - started,
        }
    except Exception:
        return {"error": traceback.format_exc(limit=-6)}
