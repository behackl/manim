"""Point clouds (:class:`.RPointCloud`) on the OpenGL renderer: one instanced quad per
point, drawn by the ``point_sprite`` shaders.

Per-point arrays (positions, colours, sizes) are uploaded once per array, keyed by
the array object (frozen field arrays are shared by copies of a cloud, and a new
array is a new value), and freed when no cloud drew them for a frame. A moving or
fading cloud uploads nothing: its placement and opacity are uniforms.

Density clouds (``look.density``) count overlapping points in a float target
(``R32F``: counts stay exact far beyond what a half float holds), then colour the
counts by the density ramp into the frame, with the cloud's opacity applied there.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any

import moderngl
import numpy as np

from manim.renderer.opengl.shader import Shader
from manim.renderer.snapshot import RNode, RPointCloud, size_scale

if TYPE_CHECKING:
    from manim.renderer.opengl._drawing import DrawTarget
    from manim.renderer.opengl.renderer import OpenGLRenderer

__all__ = ["PointClouds"]

_SHAPES = {"disc": 0.0, "square": 1.0, "sphere": 2.0, "gaussian": 3.0}
_CORNERS = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype="f4")
_SCALES = {"linear": 0.0, "log": 1.0, "normalized": 2.0}

_RAMP_VERTEX = """
#version 330
in vec2 corner;
out vec2 v_uv;
void main(){ v_uv = corner * 0.5 + 0.5; gl_Position = vec4(corner, 0.0, 1.0); }
"""
_RAMP_FRAGMENT = """
#version 330
in vec2 v_uv;
uniform sampler2D counts;
uniform vec4 ramp[8];
uniform int stops;
uniform float scale;      // 0 linear, 1 log, 2 normalized
uniform float top;        // the count shown with the last stop
uniform float opacity;
out vec4 frag_color;
void main(){
    float count = texture(counts, v_uv).r;
    if (count <= 0.0) discard;
    float t;
    if (scale < 0.5) t = count / top;
    else if (scale < 1.5) t = log(1.0 + count) / log(1.0 + top);
    else t = count / max(top, 1e-6);
    t = clamp(t, 0.0, 1.0) * float(stops - 1);
    int i = min(int(t), stops - 2);
    vec4 color = mix(ramp[i], ramp[i + 1], t - float(i));
    frag_color = vec4(color.rgb, color.a * opacity);
}
"""


class _Upload:
    """A per-point array on the GPU, kept while clouds draw it."""

    __slots__ = ("buffer", "source")

    def __init__(self, buffer: moderngl.Buffer, source: np.ndarray) -> None:
        self.buffer = buffer
        #: The array uploaded (kept alive, so its id is not reused while cached).
        self.source = source


class PointClouds:
    """Draws point clouds for one OpenGL renderer; keeps their uploads."""

    def __init__(self, renderer: OpenGLRenderer) -> None:
        self._renderer = renderer
        self._program: moderngl.Program | None = None
        self._ramp: moderngl.Program | None = None
        self._corners: moderngl.Buffer | None = None
        self._uploads: dict[int, _Upload] = {}
        self._used: set[int] = set()
        self._counts: tuple[moderngl.Texture, moderngl.Framebuffer] | None = None
        #: How many arrays were uploaded (for tests and measurements).
        self.uploaded = 0

    # Uploads

    def _buffer(self, array: np.ndarray, dtype: str, columns: int) -> moderngl.Buffer:
        key = id(array)
        self._used.add(key)
        upload = self._uploads.get(key)
        if upload is not None and upload.source is array:
            return upload.buffer
        data = np.ascontiguousarray(np.asarray(array, dtype=dtype).reshape(-1, columns))
        buffer = self._renderer.context.buffer(data.tobytes())
        self._uploads[key] = _Upload(buffer, array)
        self.uploaded += 1
        return buffer

    def _constant(self, value: np.ndarray, count: int, dtype: str) -> moderngl.Buffer:
        """A buffer of ``value`` repeated ``count`` times, kept by value and count."""
        key = ("const", count, tuple(np.asarray(value, dtype=float).ravel()))
        upload = self._uploads.get(key)  # type: ignore[call-overload]
        self._used.add(key)  # type: ignore[arg-type]
        if upload is not None:
            return upload.buffer
        data = np.ascontiguousarray(
            np.broadcast_to(np.asarray(value, dtype=dtype), (count, *np.shape(value)))
        )
        buffer = self._renderer.context.buffer(data.tobytes())
        self._uploads[key] = _Upload(buffer, data)  # type: ignore[index]
        self.uploaded += 1
        return buffer

    def next_frame(self) -> None:
        """Free the uploads no cloud drew since the last call."""
        for key in list(self._uploads):
            if key not in self._used:
                self._uploads.pop(key).buffer.release()
        self._used = set()

    def release(self) -> None:
        for upload in self._uploads.values():
            upload.buffer.release()
        self._uploads.clear()
        self._used = set()
        if self._counts is not None:
            for item in self._counts:
                item.release()
            self._counts = None
        for item in (self._corners,):
            if item is not None:
                item.release()
        self._program = self._ramp = self._corners = None

    # Drawing

    def draw(
        self,
        node: RNode,
        cloud: RPointCloud,
        target: DrawTarget,
        shift: np.ndarray | None,
    ) -> None:
        first, count = cloud.start, cloud.stop - cloud.start
        if count <= 0 or node.alpha <= 0:
            return
        context = self._renderer.context
        if self._program is None:
            self._program = Shader(context, name="point_sprite").shader_program
            self._corners = context.buffer(_CORNERS.tobytes())
        program = self._program
        n = len(cloud.points)
        positions = self._buffer(cloud.points, "f4", 3)
        colors = (
            self._buffer(cloud.colors, "f4", 4)
            if cloud.colors is not None
            else self._constant(np.asarray(cloud.color), n, "f4")
        )
        sizes = (
            self._buffer(cloud.sizes, "f4", 1)
            if cloud.sizes is not None
            else self._constant(np.array([cloud.size]), n, "f4")
        )
        look = cloud.look
        for name, value in target.uniforms.items():
            _set(program, name, value)
        if node.transform is None:
            linear, offset = np.identity(3), np.zeros(3)
        else:
            matrix = np.asarray(node.transform, dtype=float)
            linear, offset = matrix[:3, :3], matrix[:3, 3]
        if shift is not None:
            offset = offset + shift
        width, height = target.size
        frame_height = target.view.frame_shape[1]
        pixel_scale = sum(target.size) / sum(target.reference_size)
        in_pixels = look.size_units == "pixels"
        _set(program, "model_linear", tuple(linear.T.flatten()))
        _set(program, "model_offset", tuple(offset))
        _set(program, "pixel_shape", (float(width), float(height)))
        _set(program, "pixels_per_unit", height / frame_height)
        _set(program, "size_in_pixels", float(in_pixels))
        _set(program, "model_scale", size_scale(node.transform))
        _set(program, "min_pixels", look.min_pixels)
        _set(program, "max_pixels", look.max_pixels)
        _set(
            program, "pad", 2.0 * look.glow + (0.6 if look.shape == "gaussian" else 0.0)
        )
        _set(program, "snap", float(look.shape == "square"))
        _set(program, "shape", _SHAPES.get(look.shape, 0.0))
        _set(program, "outline_width", look.outline_width)
        _set(program, "outline_color", tuple(look.outline_color))
        _set(program, "glow", look.glow)
        # Pixel sizes are meant at the reference frame size, as stroke widths: the
        # shader scales them to the target as Cairo and PMobject do.
        _set(program, "pixel_scale", pixel_scale)
        array = self._array(program, positions, colors, sizes, first)
        try:
            if look.density:
                self._draw_density(node, cloud, target, array, count)
                return
            additive = look.blend in ("add", "max")
            _set(program, "additive", float(additive))
            _set(program, "opacity", float(node.alpha))
            if look.shape == "sphere" and look.blend == "over":
                # Spheres hide what is behind them, as meshes do (each a flat
                # quad at its centre's depth).
                context.enable(moderngl.DEPTH_TEST)
                context.depth_func = "<="
            else:
                context.disable(moderngl.DEPTH_TEST)
            context.enable(moderngl.BLEND)
            if look.blend == "over":
                context.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            else:
                context.blend_func = (moderngl.ONE, moderngl.ONE)
                if look.blend == "max":
                    context.blend_equation = moderngl.MAX
            target.framebuffer.use()
            array.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=count)
        finally:
            context.disable(moderngl.DEPTH_TEST)
            context.blend_equation = moderngl.FUNC_ADD
            context.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            array.release()

    def _array(
        self,
        program: moderngl.Program,
        positions: moderngl.Buffer,
        colors: moderngl.Buffer,
        sizes: moderngl.Buffer,
        first: int,
    ) -> moderngl.VertexArray:
        """A vertex array of the corners and the per-point buffers, these bound from
        point ``first`` on (OpenGL 3.3 has no base instance: a byte offset does it).
        """
        array = self._renderer.context.vertex_array(program, [])
        array.bind(program["corner"].location, "f", self._corners, "2f")
        for name, buffer, columns in (
            ("point", positions, 3),
            ("color", colors, 4),
            ("size", sizes, 1),
        ):
            try:
                location = program[name].location
            except KeyError:
                continue
            array.bind(
                location,
                "f",
                buffer,
                f"{columns}f",
                offset=4 * columns * first,
                divisor=1,
            )
        return array

    def _draw_density(
        self,
        node: RNode,
        cloud: RPointCloud,
        target: DrawTarget,
        array: moderngl.VertexArray,
        count: int,
    ) -> None:
        context = self._renderer.context
        look = cloud.look
        size = target.size
        if self._counts is None or self._counts[0].size != size:
            if self._counts is not None:
                for item in self._counts:
                    item.release()
            texture = context.texture(size, 1, dtype="f4")
            texture.filter = (moderngl.NEAREST, moderngl.NEAREST)
            self._counts = (texture, context.framebuffer(color_attachments=[texture]))
        texture, framebuffer = self._counts
        framebuffer.use()
        framebuffer.clear(0.0, 0.0, 0.0, 0.0)
        program = self._program
        assert program is not None
        # Each point adds its coverage (times its colour's alpha) to the count.
        _set(program, "additive", 1.0)
        _set(program, "opacity", 1.0)
        context.disable(moderngl.DEPTH_TEST)
        context.enable(moderngl.BLEND)
        context.blend_func = (moderngl.ONE, moderngl.ONE)
        array.render(moderngl.TRIANGLE_STRIP, vertices=4, instances=count)
        top = float(look.density_max)
        if look.density_scale == "normalized":
            counts = np.frombuffer(texture.read(), dtype="f4")
            top = float(counts.max()) if len(counts) else 0.0
            if top <= 0:
                return
        if self._ramp is None:
            self._ramp = context.program(
                vertex_shader=_RAMP_VERTEX, fragment_shader=_RAMP_FRAGMENT
            )
        ramp = self._ramp
        stops = np.zeros((8, 4), dtype="f4")
        colors = np.asarray(look.density_ramp, dtype="f4")[:8]
        stops[: len(colors)] = colors
        _set(ramp, "ramp", tuple(map(tuple, stops)))
        _set(ramp, "stops", len(colors))
        _set(ramp, "scale", _SCALES.get(look.density_scale, 1.0))
        _set(ramp, "top", max(top, 1e-6))
        _set(ramp, "opacity", float(node.alpha))
        _set(ramp, "counts", 0)
        texture.use(0)
        quad = context.vertex_array(ramp, [(self._corners, "2f", "corner")])
        try:
            context.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
            target.framebuffer.use()
            quad.render(moderngl.TRIANGLE_STRIP)
        finally:
            quad.release()


def _set(program: moderngl.Program, name: str, value: Any) -> None:
    """Set a uniform, if the program has it (unused ones are compiled away)."""
    with contextlib.suppress(KeyError):
        program[name].value = value
