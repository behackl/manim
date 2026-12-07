"""Render objects as bytes: the packets of ``native/src/wire/README.md``.

The classes here take the arguments of the native render objects
(``manim._native.RGroup``, ``RShape2D``, ``Fill``, ...), so the
:class:`~manim.renderer.wgpu.convert.Converter` builds the same tree from
them. They hold plain values and an id; a :class:`PacketWriter` turns a
frame's tree into one packet:

- every object is sent the first time a frame uses it, and later frames
  name it by id: the converter keeps the objects of what did not change, so
  an unchanged mobject costs nothing;
- an object Python no longer holds is released in the next packet, and the
  native side drops it.

Nothing here needs ``manim._native``: in a browser the packet goes through
JavaScript to the WebAssembly renderer.
"""

from __future__ import annotations

import itertools as it
import struct
import weakref
from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = [
    "Fill",
    "MeshData",
    "PacketWriter",
    "PbrMaterial",
    "RCurve3D",
    "RGroup",
    "RPointCloud",
    "RPointLight",
    "RShape2D",
    "RShape3D",
    "Stroke",
    "Texture",
]

MAGIC = b"MNMW"
VERSION = 2

# Op tags (README.md).
_POINTS, _FILL, _STROKE, _MESH, _MATERIAL, _TEXTURE, _CLOUD = 1, 2, 3, 4, 5, 6, 7
_NODE, _RELEASE, _FRAME = 16, 32, 48
# Node kinds.
_GROUP, _SHAPE_2D, _CURVE_3D, _SHAPE_3D, _POINTS_NODE, _LIGHT = 0, 2, 3, 4, 5, 6
_CAST_SHADOWS = 1

_POINT_SHAPES = {"disc": 0, "square": 1, "sphere": 2, "gaussian": 3}
_POINT_BLENDS = {"over": 0, "add": 1, "max": 2}
_GPUS = {"high-performance": 0, "low-power": 1}
_MEMORY = {"compact": 0, "fast": 1}
_SHADOW_METHODS = {"pcss": 0, "pcf": 1}
_EFFECT_BLOOM, _EFFECT_SHADER = 0, 1
_EFFECT_STAGES = {"lit": 0, "frame": 1}

_ids = it.count(1)
#: uids of render objects made without one (the native side's new_uid
#: counts from 1; these stay far above).
_uids = it.count(1 << 56)
#: The live packet writers: each releases what it sent of a dropped object.
_writers: weakref.WeakSet[PacketWriter] = weakref.WeakSet()
_NAN = float("nan")


def _dropped(id_: int) -> None:
    """Python dropped the object of ``id_``: the writers that sent it release it
    in their next packet.
    """
    for writer in _writers:
        if id_ in writer._sent:
            writer._released.append(id_)


class _Sent:
    """Something the native side keeps under ``id`` once sent."""

    __slots__ = ("__weakref__", "id")

    def __init__(self) -> None:
        self.id = next(_ids)
        weakref.finalize(self, _dropped, self.id)

    def children(self) -> Sequence[_Sent]:
        """What must be sent before it."""
        return ()

    def op(self) -> tuple[int, list[bytes]]:
        raise NotImplementedError


# -- values --------------------------------------------------------------------------


def _f64(values: Any, columns: int | None = None) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype="<f8")
    return array.reshape(-1) if columns is None else array.reshape(-1, columns)


def _f32(values: Any, columns: int | None = None) -> np.ndarray:
    array = np.ascontiguousarray(values, dtype="<f4")
    return array.reshape(-1) if columns is None else array.reshape(-1, columns)


def _colors(color: Any) -> np.ndarray:
    return np.ones((1, 3)) if color is None else _f64(color, 3)


def _scalars(values: Any, default: float) -> np.ndarray:
    return np.array([default]) if values is None else _f64(values)


def _padded(array: np.ndarray) -> list[bytes]:
    data = array.tobytes()
    return [data, bytes(-len(data) % 8)]


class Points(_Sent):
    __slots__ = ("data", "dimension")

    def __init__(self, points: Any, dimension: int) -> None:
        super().__init__()
        self.dimension = dimension
        self.data = (
            np.zeros((0, dimension))
            if points is None or len(points) == 0
            else _f64(points, dimension)
        )

    def op(self) -> tuple[int, list[bytes]]:
        head = struct.pack("<QII", self.id, self.dimension, len(self.data))
        return _POINTS, [head, *_padded(self.data)]


class Texture(_Sent):
    __slots__ = ("pixels",)

    def __init__(self, image: Any) -> None:
        super().__init__()
        pixels = np.ascontiguousarray(image, dtype=np.uint8)
        if pixels.ndim != 3 or pixels.shape[2] != 4:
            raise ValueError("a texture is an (H, W, 4) uint8 array")
        self.pixels = pixels

    def op(self) -> tuple[int, list[bytes]]:
        height, width = self.pixels.shape[:2]
        head = struct.pack("<QII", self.id, width, height)
        return _TEXTURE, [head, *_padded(self.pixels)]


class Fill(_Sent):
    __slots__ = ("colors", "image", "opacities")

    def __init__(self, color: Any = None, opacity: Any = None, image: Any = None):
        super().__init__()
        self.colors = _colors(color)
        self.opacities = _scalars(opacity, 0.0)
        self.image: Texture | None = image

    def children(self) -> Sequence[_Sent]:
        return () if self.image is None else (self.image,)

    def op(self) -> tuple[int, list[bytes]]:
        image = 0 if self.image is None else self.image.id
        head = struct.pack(
            "<QQII", self.id, image, len(self.colors), len(self.opacities)
        )
        return _FILL, [head, *_padded(self.colors), *_padded(self.opacities)]


class Stroke(_Sent):
    __slots__ = ("cap", "colors", "joints", "opacities", "widths")

    def __init__(
        self,
        color: Any = None,
        opacity: Any = None,
        width: Any = None,
        joint: Any = None,
        cap: int = 0,
    ) -> None:
        super().__init__()
        self.colors = _colors(color)
        self.opacities = _scalars(opacity, 1.0)
        self.widths = _scalars(width, 4.0)
        self.joints = np.ascontiguousarray(
            [0] if joint is None else np.reshape(joint, -1), dtype="<u4"
        )
        self.cap = int(cap)

    def op(self) -> tuple[int, list[bytes]]:
        head = struct.pack(
            "<QIIIIII",
            self.id,
            self.cap,
            len(self.colors),
            len(self.opacities),
            len(self.widths),
            len(self.joints),
            0,
        )
        arrays = (self.colors, self.opacities, self.widths, self.joints)
        return _STROKE, [head, *(part for a in arrays for part in _padded(a))]


class MeshData(_Sent):
    __slots__ = ("indices", "normals", "positions", "tangents", "uvs")

    def __init__(
        self,
        positions: Any,
        indices: Any,
        normals: Any,
        uvs: Any = None,
        tangents: Any = None,
    ) -> None:
        super().__init__()
        self.positions = _f32(positions, 3)
        self.normals = _f32(normals, 3)
        self.indices = np.ascontiguousarray(np.reshape(indices, -1), dtype="<u4")
        self.uvs = None if uvs is None else _f32(uvs, 2)
        self.tangents = None if tangents is None else _f32(tangents, 4)

    def op(self) -> tuple[int, list[bytes]]:
        flags = (self.uvs is not None) | (self.tangents is not None) << 1
        head = struct.pack(
            "<QIIII", self.id, len(self.positions), len(self.indices), flags, 0
        )
        arrays = [self.positions, self.normals]
        arrays += [a for a in (self.uvs, self.tangents) if a is not None]
        arrays.append(self.indices)
        return _MESH, [head, *(part for a in arrays for part in _padded(a))]


_TEXTURE_SLOTS = (
    "base_color_texture",
    "metallic_roughness_texture",
    "normal_texture",
    "occlusion_texture",
    "emissive_texture",
)


class PbrMaterial(_Sent):
    __slots__ = ("factors", "textures")

    def __init__(
        self,
        base_color: Any = None,
        opacity: float = 1.0,
        metallic: float = 0.0,
        roughness: float = 0.5,
        emissive: Any = None,
        emissive_strength: float = 1.0,
        normal_scale: float = 1.0,
        occlusion_strength: float = 1.0,
        surface_shader: Any = None,
        **textures: Texture | None,
    ) -> None:
        super().__init__()
        if surface_shader is not None:
            raise NotImplementedError("surface shaders are not sent as bytes yet")
        unknown = textures.keys() - set(_TEXTURE_SLOTS)
        if unknown:
            raise TypeError(f"unknown material arguments {sorted(unknown)}")
        base = (1.0, 1.0, 1.0) if base_color is None else base_color
        glow = (0.0, 0.0, 0.0) if emissive is None else emissive
        self.factors = np.array(
            [*base, opacity, metallic, roughness, *glow, emissive_strength,
             normal_scale, occlusion_strength],
            dtype="<f8",
        )  # fmt: skip
        self.textures = [textures.get(slot) for slot in _TEXTURE_SLOTS]

    def children(self) -> Sequence[_Sent]:
        return [t for t in self.textures if t is not None]

    def op(self) -> tuple[int, list[bytes]]:
        ids = [0 if t is None else t.id for t in self.textures] + [0]
        return _MATERIAL, [
            struct.pack("<Q", self.id),
            self.factors.tobytes(),
            struct.pack("<6Q", *ids),
        ]


class _Cloud(_Sent):
    __slots__ = ("colors", "positions", "sizes")

    def __init__(self, positions: Any, colors: Any, sizes: Any) -> None:
        super().__init__()
        self.positions = (
            np.zeros((0, 3), "<f4")
            if positions is None or len(positions) == 0
            else _f32(positions, 3)
        )
        self.colors = np.ones((1, 4), "<f4") if colors is None else _f32(colors, 4)
        self.sizes = np.ones(1, "<f4") if sizes is None else _f32(sizes)

    def op(self) -> tuple[int, list[bytes]]:
        head = struct.pack(
            "<QIIII",
            self.id,
            len(self.positions),
            len(self.colors),
            len(self.sizes),
            0,
        )
        arrays = (self.positions, self.colors, self.sizes)
        return _CLOUD, [head, *(part for a in arrays for part in _padded(a))]


# -- nodes ---------------------------------------------------------------------------


def _transform(transform: Any) -> bytes:
    """A node's transform: kind (0 identity, 1 position-rotation-scale, 2 affine)
    and 16 numbers.
    """
    values = np.zeros(16)
    if transform is None:
        return struct.pack("<II", 0, 0) + values.tobytes()
    if hasattr(transform, "rotation"):
        # numpy-quaternion components are (w, x, y, z); sent as x, y, z, w.
        w, x, y, z = transform.rotation.components
        values[:10] = [*transform.position, x, y, z, w, *transform.scale]
        return struct.pack("<II", 1, 0) + values.astype("<f8").tobytes()
    matrix = np.asarray(transform, dtype="<f8").reshape(4, 4)
    # Column by column, as the native side reads matrices.
    return struct.pack("<II", 2, 0) + matrix.T.tobytes()


class _Node(_Sent):
    """A render object: uid, transform, alpha and its kind's fields."""

    __slots__ = ("alpha", "transform", "uid")
    kind = -1
    flags = 0

    def __init__(self, transform: Any, alpha: float, uid: int | None) -> None:
        super().__init__()
        self.transform = transform
        self.alpha = float(alpha)
        self.uid = next(_uids) if uid is None else int(uid)

    def fields(self) -> list[bytes]:
        return []

    def op(self) -> tuple[int, list[bytes]]:
        head = struct.pack(
            "<QQIId", self.id, self.uid, self.kind, self.flags, self.alpha
        )
        return _NODE, [head, _transform(self.transform), *self.fields()]


class RGroup(_Node):
    __slots__ = ("nodes",)
    kind = _GROUP

    def __init__(
        self,
        transform: Any = None,
        *,
        alpha: float = 1.0,
        uid: int | None = None,
        children: Sequence[_Node] = (),
    ) -> None:
        super().__init__(transform, alpha, uid)
        self.nodes = list(children)

    def children(self) -> Sequence[_Sent]:
        return self.nodes

    def fields(self) -> list[bytes]:
        ids = np.fromiter((n.id for n in self.nodes), "<u8", len(self.nodes))
        return [struct.pack("<II", len(self.nodes), 0), ids.tobytes()]


_DEFAULT_STROKE: Stroke | None = None
_DEFAULT_FILL: Fill | None = None


class _Path(_Node):
    __slots__ = ("cast_shadows", "points", "stroke")
    dimension = 3

    def __init__(
        self,
        transform: Any,
        alpha: float,
        uid: int | None,
        points: Any,
        stroke: Stroke | None,
        cast_shadows: bool,
    ) -> None:
        global _DEFAULT_STROKE
        super().__init__(transform, alpha, uid)
        self.points = Points(points, self.dimension)
        if stroke is None:
            _DEFAULT_STROKE = _DEFAULT_STROKE or Stroke()
            stroke = _DEFAULT_STROKE
        self.stroke = stroke
        self.cast_shadows = cast_shadows

    @property
    def flags(self) -> int:  # type: ignore[override]
        return _CAST_SHADOWS if self.cast_shadows else 0

    def children(self) -> Sequence[_Sent]:
        return (self.points, self.stroke)

    def fields(self) -> list[bytes]:
        return [struct.pack("<QQ", self.points.id, self.stroke.id)]


class RShape2D(_Path):
    __slots__ = ("fill",)
    kind = _SHAPE_2D
    dimension = 2

    def __init__(
        self,
        transform: Any = None,
        *,
        alpha: float = 1.0,
        uid: int | None = None,
        points: Any = None,
        stroke: Stroke | None = None,
        cast_shadows: bool = True,
        fill: Fill | None = None,
    ) -> None:
        global _DEFAULT_FILL
        super().__init__(transform, alpha, uid, points, stroke, cast_shadows)
        if fill is None:
            _DEFAULT_FILL = _DEFAULT_FILL or Fill()
            fill = _DEFAULT_FILL
        self.fill = fill

    def children(self) -> Sequence[_Sent]:
        return (self.points, self.stroke, self.fill)

    def fields(self) -> list[bytes]:
        return [*super().fields(), struct.pack("<Q", self.fill.id)]


class RCurve3D(_Path):
    __slots__ = ()
    kind = _CURVE_3D

    def __init__(
        self,
        transform: Any = None,
        *,
        alpha: float = 1.0,
        uid: int | None = None,
        points: Any = None,
        stroke: Stroke | None = None,
        cast_shadows: bool = True,
    ) -> None:
        super().__init__(transform, alpha, uid, points, stroke, cast_shadows)


class RShape3D(_Node):
    __slots__ = ("cast_shadows", "material", "mesh")
    kind = _SHAPE_3D

    def __init__(
        self,
        transform: Any = None,
        *,
        alpha: float = 1.0,
        uid: int | None = None,
        mesh: MeshData | None = None,
        material: PbrMaterial | None = None,
        cast_shadows: bool = True,
    ) -> None:
        super().__init__(transform, alpha, uid)
        self.mesh = mesh or MeshData(np.zeros((0, 3)), [], np.zeros((0, 3)))
        self.material = material or PbrMaterial()
        self.cast_shadows = cast_shadows

    @property
    def flags(self) -> int:  # type: ignore[override]
        return _CAST_SHADOWS if self.cast_shadows else 0

    def children(self) -> Sequence[_Sent]:
        return (self.mesh, self.material)

    def fields(self) -> list[bytes]:
        return [struct.pack("<QQ", self.mesh.id, self.material.id)]


class RPointCloud(_Node):
    __slots__ = ("cloud", "look")
    kind = _POINTS_NODE

    def __init__(
        self,
        transform: Any = None,
        *,
        alpha: float = 1.0,
        uid: int | None = None,
        positions: Any = None,
        colors: Any = None,
        sizes: Any = None,
        share: RPointCloud | None = None,
        shape: str = "square",
        size_units: str = "pixels",
        pixel_scale: float = 1.0,
        min_pixels: float = 1.0,
        max_pixels: float = 256.0,
        blend: str = "over",
        outline_width: float = 0.0,
        outline_color: Any = None,
        glow: float = 0.0,
        start: int = 0,
        stop: int | None = None,
    ) -> None:
        super().__init__(transform, alpha, uid)
        self.cloud = (
            share.cloud if share is not None else _Cloud(positions, colors, sizes)
        )
        outline = (0.0, 0.0, 0.0, 1.0) if outline_color is None else outline_color
        outline = np.resize(np.asarray(outline, dtype=float), 4)
        if outline_color is not None and np.size(outline_color) == 3:
            outline[3] = 1.0
        self.look = struct.pack(
            "<III4f4ffII",
            _POINT_SHAPES[shape],
            _POINT_BLENDS[blend],
            {"scene": 0, "pixels": 1}[size_units],
            pixel_scale,
            min_pixels,
            max_pixels,
            outline_width,
            *outline,
            glow,
            start,
            0xFFFFFFFF if stop is None else stop,
        )

    def with_transform(self, transform: Any) -> RPointCloud:
        """This node placed by ``transform`` instead; its data is shared (and not
        sent again).
        """
        moved = RPointCloud.__new__(RPointCloud)
        _Node.__init__(moved, transform, self.alpha, self.uid)
        moved.cloud, moved.look = self.cloud, self.look
        return moved

    def children(self) -> Sequence[_Sent]:
        return (self.cloud,)

    def fields(self) -> list[bytes]:
        return [struct.pack("<Q", self.cloud.id), self.look]


class RPointLight(_Node):
    __slots__ = ("cast_shadows", "light")
    kind = _LIGHT

    def __init__(
        self,
        transform: Any = None,
        *,
        alpha: float = 1.0,
        uid: int | None = None,
        color: Any = None,
        intensity: float = 20.0,
        cast_shadows: bool = True,
        size: float = 0.1,
        range: float | None = None,  # noqa: A002 (the native keyword)
    ) -> None:
        super().__init__(transform, alpha, uid)
        rgb = (1.0, 1.0, 1.0) if color is None else color
        self.cast_shadows = cast_shadows
        self.light = struct.pack(
            "<II8d",
            1,  # a point light
            0,
            *rgb,
            intensity,
            size,
            _NAN if range is None else range,
            _NAN,
            _NAN,
        )

    @property
    def flags(self) -> int:  # type: ignore[override]
        return _CAST_SHADOWS if self.cast_shadows else 0

    def fields(self) -> list[bytes]:
        return [self.light]


# -- packets -------------------------------------------------------------------------


def _camera(camera: Any) -> bytes:
    if camera is None:
        return _transform(None) + struct.pack("<6d", 1.0, _NAN, 0.1, 100.0, 1.0, 0.0)
    fov = _NAN if camera.field_of_view is None else camera.field_of_view
    return _transform(camera.transform) + struct.pack(
        "<6d",
        camera.frame_height,
        fov,
        camera.near,
        camera.far,
        camera.focus_distance,
        camera.aperture,
    )


def _frame(root: _Node, config: Any, overlay: tuple[_Node, Any] | None) -> bytes:
    """The ``FRAME`` op's body for ``config`` (a ``_NativeConfig``)."""
    flags = (
        bool(config.hide_camera_views)
        | bool(config.default_lights) << 1
        | bool(config.shadows) << 2
    )
    aspect = _NAN if config.view_aspect is None else config.view_aspect
    parts = [
        struct.pack(
            "<QQIIiIIIII4fIIII",
            root.id,
            0 if overlay is None else overlay[0].id,
            config.pixel_width,
            config.pixel_height,
            config.msaa_samples,
            config.shadow_resolution,
            _GPUS[config.gpu],
            _MEMORY[config.gpu_memory],
            config.tone_map.value,
            _SHADOW_METHODS[config.shadow_method.value],
            *config.background_rgba,
            flags,
            config.shadow_samples,
            config.shadow_share,
            config.shadow_index,
        ),
        struct.pack(
            "<11d",
            aspect,
            *config.jitter,
            config.time,
            config.layer_depth_step,
            config.exposure,
            *config.ambient_rgb,
            config.ambient_intensity,
            config.shadow_softness,
        ),
        _camera(config.camera),
        _camera(None if overlay is None else overlay[1]),
        struct.pack("<II", len(config.camera_views), 0),
    ]
    for view in config.camera_views:
        parts.append(struct.pack("<Qdd", view.uid, view.width, view.height))
        parts.append(_camera(view.camera))
    effects = config.effect_chain
    parts.append(struct.pack("<II", len(effects), 0))
    parts.extend(_effect(effect) for effect in effects)
    return b"".join(parts)


def _effect(effect: tuple) -> bytes:
    """An effect of ``_NativeConfig.effect_chain`` at the end of ``FRAME``."""
    kind = effect[0]
    if kind == "bloom":
        _, threshold, knee, intensity, radius, levels = effect
        return struct.pack(
            "<II4f", _EFFECT_BLOOM, levels, threshold, knee, intensity, radius
        )
    if kind == "shader":
        _, code, stage, values = effect
        code = code.encode()
        return b"".join(
            [
                struct.pack(
                    "<IIIIII",
                    _EFFECT_SHADER,
                    _EFFECT_STAGES[stage],
                    len(code),
                    len(values),
                    0,
                    0,
                ),
                *_padded(np.frombuffer(code, dtype=np.uint8)),
                *_padded(_f32(values)),
            ]
        )
    raise ValueError(f"unknown effect {kind!r}")


class PacketWriter:
    """Writes a frame's tree as a packet; remembers what it sent."""

    def __init__(self) -> None:
        self._sent: set[int] = set()
        #: Sent ids whose objects Python dropped since the last packet.
        self._released: list[int] = []
        _writers.add(self)
        #: Bytes of the last packet by op: (count, bytes).
        self.last_stats: dict[str, tuple[int, int]] = {}

    def packet(
        self, root: _Node, config: Any, overlay: tuple[_Node, Any] | None = None
    ) -> bytes:
        chunks: list[bytes] = [MAGIC, struct.pack("<HH", VERSION, 0)]
        stats: dict[str, list[int]] = {}

        def emit(tag: int, parts: list[bytes], name: str) -> None:
            body = b"".join(parts)
            body += bytes(-len(body) % 8)
            chunks.append(struct.pack("<HHI", tag, 0, len(body)))
            chunks.append(body)
            entry = stats.setdefault(name, [0, 0])
            entry[0] += 1
            entry[1] += 8 + len(body)

        # Children before parents, each object once: an explicit stack, as
        # trees can be deep.
        sent = self._sent
        stack: list[tuple[_Sent, bool]] = [(root, False)]
        if overlay is not None:
            stack.append((overlay[0], False))
        while stack:
            item, expanded = stack.pop()
            if item.id in sent:
                continue
            if expanded:
                sent.add(item.id)
                tag, parts = item.op()
                emit(tag, parts, type(item).__name__)
                continue
            stack.append((item, True))
            stack.extend((child, False) for child in reversed(item.children()))
        released, self._released = self._released, []
        if released:
            sent.difference_update(released)
            ids = np.asarray(released, dtype="<u8")
            emit(_RELEASE, [struct.pack("<II", len(ids), 0), ids.tobytes()], "release")
        emit(_FRAME, [_frame(root, config, overlay)], "frame")
        self.last_stats = {name: (n, size) for name, (n, size) in stats.items()}
        return b"".join(chunks)
