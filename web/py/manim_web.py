"""manim in a browser: scenes rendered as packets for the WebAssembly player.

``run(code, scene_name, sink)`` executes ``code``, renders the scene with a
renderer that writes each frame as a render packet (``manim.renderer.wgpu.wire``)
and passes it to ``sink(packet_bytes)``. The result includes a scene timeline and
a mapping from logical scene frames to packets.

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
from manim._run.loop import _Frame, _Play, _RunListener
from manim.renderer.protocol import (
    PreviewRequest,
    RendererCapabilities,
    RendererState,
)
from manim.renderer.wgpu import wire
from manim.renderer.wgpu.convert import Converter, NativeOptions, native_config

__all__ = ["Live", "run", "start_live"]


class _NoPixels:
    """A frame drawn on the canvas, not here: it has no pixels to read."""

    def __init__(self, size: tuple[int, int]) -> None:
        self.size = size

    def pixels(self) -> Any:
        width, height = self.size
        return np.zeros((height, width, 4), dtype=np.uint8)


class PacketRenderer:
    """A renderer whose frames go to ``sink`` as render packets."""

    def __init__(
        self,
        sink: Callable[[bytes], None],
        options: NativeOptions,
        checkpoint_every: int = 0,
    ) -> None:
        self.sink = sink
        self.options = options
        self._converter = Converter(wire)
        self._writer = wire.PacketWriter()
        self.checkpoint_every = checkpoint_every
        self._state = RendererState.OPEN
        self.frames = 0
        self.bytes = 0

    @property
    def state(self) -> RendererState:
        return self._state

    def render(self, nodes: Any, render_config: Any, /) -> _NoPixels:
        if self.checkpoint_every and self.frames and self.frames % self.checkpoint_every == 0:
            # The next packet bootstraps a fresh decoder, including objects that
            # were unchanged across this boundary.
            self._writer = wire.PacketWriter()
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
    checkpoint_every: int = 60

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
        return PacketRenderer(self.sink, self.options, self.checkpoint_every)


class _CaptureFrames(_RunListener):
    """Match logical output frames to packets without expanding frozen waits."""

    def __init__(self, renderer: PacketRenderer) -> None:
        self.renderer = renderer
        self.spans: list[tuple[int, int, int]] = []
        self._play_start = 0

    def play_started(self, play: _Play) -> None:
        self._play_start = len(self.spans)

    def frame(self, frame: _Frame) -> None:
        if frame.play.in_output and frame.repeat:
            frame.drawn()
            self.spans.append((frame.index, frame.repeat, self.renderer.frames - 1))

    def play_failed(self, play: _Play) -> None:
        # A scene may catch the exception and continue. Packets already sent
        # stay in the decoder stream, but are no longer seek targets.
        del self.spans[self._play_start:]


def run(
    code: str,
    scene_name: str | None,
    sink: Callable[[bytes], None],
    width: int = 960,
    height: int = 540,
    frame_rate: int = 30,
    checkpoint_every: int = 60,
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
        factory = Packets(sink, checkpoint_every=checkpoint_every)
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
            manager = scene._get_manager()
            renderer = scene.renderer
            frames = _CaptureFrames(renderer)
            manager._add_listener(frames)
            manager.capture_timeline = True
            scene.render()
        global _last_scene
        _last_scene = (scene, sink, width, height)
        return {
            "scene": chosen.__name__,
            "timeline": manager.timeline.to_dict(),
            "spans": frames.spans,
            "checkpoint_every": factory.checkpoint_every,
            "frames": renderer.frames,
            "bytes": renderer.bytes,
            "seconds": time.perf_counter() - started,
        }
    except Exception:
        return {"error": traceback.format_exc(limit=-6)}


# -- interactive mode ---------------------------------------------------------------

#: The scene of the last run, its sink and size: interactive mode goes on from
#: where its animation ended.
_last_scene: tuple[Any, Callable[[bytes], None], int, int] | None = None

#: Browser key names to the codes manim's key handlers get (pyglet's, as in the
#: OpenGL preview window): characters by their code point.
_SPECIAL_KEYS = {"Shift": 65505, "Control": 65507, "Alt": 65513, "Meta": 65511,
                 "ArrowLeft": 65361, "ArrowUp": 65362, "ArrowRight": 65363,
                 "ArrowDown": 65364, "Enter": 65293, "Escape": 65307,
                 "Backspace": 65288, "Tab": 65289, " ": 32}  # fmt: skip
_BUTTONS = {0: 1, 1: 2, 2: 4}  # DOM button -> pyglet's LEFT, MIDDLE, RIGHT
_BUTTON_NAMES = {0: "LEFT", 1: "MOUSE", 2: "RIGHT"}


class _Keys:
    """The live preview manim's handlers ask for held keys (``pressed_keys``)."""

    def __init__(self) -> None:
        self.pressed_keys: set[int] = set()


class Live:
    """A rendered scene kept running: each :meth:`step` hands the canvas's input
    to the scene's handlers (``on_mouse_motion``, ``on_mouse_drag``,
    ``on_mouse_press``, ``on_mouse_scroll``, ``on_key_press``, ...), advances its
    updaters by ``dt`` and draws one frame (a packet to the sink).
    """

    def __init__(self, scene: Any, sink: Callable[[bytes], None], width: int, height: int):
        self.scene = scene
        self.width, self.height = width, height
        self.keys = _Keys()
        # The scene asks for its preview for held keys (shift pans the camera).
        self._manager = scene._get_manager()
        scene._preview = lambda: self.keys
        # A fresh renderer: the player starts over from this frame.
        self.renderer = PacketRenderer(sink, NativeOptions(msaa_samples=4))
        self.buttons = 0
        self.time = 0.0

    def _point(self, x: float, y: float, relative: bool = False) -> np.ndarray:
        """The scene point at canvas pixel ``(x, y)`` (origin top left), or the
        scene offset of a move by that many pixels; as the OpenGL preview window
        does, in the camera's frame (its plane for a 3D camera).
        """
        camera = self.scene.camera
        width, height = camera.frame_width, camera.frame_height
        offset = np.array([x / self.width * width, -y / self.height * height, 0.0])
        if relative:
            return offset
        center = np.asarray(camera.frame_center, dtype=float)
        return center + offset + np.array([-width / 2, height / 2, 0.0])

    def _key(self, key: str) -> int | None:
        if key in _SPECIAL_KEYS:
            return _SPECIAL_KEYS[key]
        return ord(key.lower()) if len(key) == 1 else None

    def handle(self, event: dict[str, Any]) -> None:
        scene, kind = self.scene, event["type"]
        if kind in ("move", "drag"):
            point = self._point(event["x"], event["y"])
            delta = self._point(event["dx"], event["dy"], relative=True)
            if self.buttons:
                # Relative moves of drags are in fractions of the frame, as the
                # orbit controls expect (window.py passes pixels / size).
                fraction = np.array([event["dx"] / self.width, -event["dy"] / self.height, 0.0])
                scene.on_mouse_drag(point, fraction, self.buttons, 0)
            else:
                scene.on_mouse_motion(point, delta)
        elif kind == "down":
            self.buttons |= _BUTTONS.get(event["button"], 1)
            scene.on_mouse_press(self._point(event["x"], event["y"]),
                                 _BUTTON_NAMES.get(event["button"], "LEFT"), 0)
        elif kind == "up":
            self.buttons &= ~_BUTTONS.get(event["button"], 1)
            release = getattr(scene, "on_mouse_release", None)
            if release is not None:
                release(self._point(event["x"], event["y"]),
                        _BUTTON_NAMES.get(event["button"], "LEFT"), 0)
        elif kind == "wheel":
            # A wheel notch is ~100 browser pixels; manim's zoom (arctan of the
            # offset) is made for pyglet's offsets of a frame fraction per notch.
            offset = float(np.clip(-event["dy"] / 2000.0, -0.08, 0.08))
            scene.on_mouse_scroll(self._point(event["x"], event["y"]),
                                  np.array([0.0, offset, 0.0]))
        elif kind in ("keydown", "keyup"):
            code = self._key(event["key"])
            if code is None:
                return
            if kind == "keydown":
                self.keys.pressed_keys.add(code)
                scene.on_key_press(code, 0)
            else:
                self.keys.pressed_keys.discard(code)
                scene.on_key_release(code, 0)

    def step(self, dt: float, events: list[dict[str, Any]]) -> dict[str, Any]:
        """Handle ``events``, advance the scene by ``dt`` seconds, draw a frame."""
        try:
            for event in events:
                self.handle(event)
            scene = self.scene
            scene.update_mobjects(dt)
            scene.update_self(dt)
            self.time += dt
            self.renderer.render(*self._manager._frame())
            return {"ok": True}
        except Exception:
            return {"error": traceback.format_exc(limit=-6)}


def start_live() -> Live | dict[str, Any]:
    """Interactive mode for the scene of the last :func:`run`."""
    if _last_scene is None:
        return {"error": "Run a scene first."}
    scene, sink, width, height = _last_scene
    return Live(scene, sink, width, height)
