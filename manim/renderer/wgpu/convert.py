"""Render snapshots (:mod:`manim.renderer.snapshot`) as the native renderer's
render objects (``manim._native``), and a :class:`.RenderConfig` as its config.

The native renderer keeps what it built from a value while the value's
``version`` holds, and a new native value gets a new version. So the native
objects made for a snapshot are kept while the snapshot's field versions stay
the same (:class:`Converter`): an unchanged mobject gives the very same native
objects, which the native resolver skips (it compares them by identity).

Paints (:mod:`manim.paint`) become native fills and strokes: one colour, or a
gradient's stops spread over the path's points. Lit paths (:class:`.Pbr`) are
drawn in the one colour the other renderers give them (:func:`.lit_color`).
Meshes get a native PBR material from their own; the frame's lights become
native point lights in the same units, and its ambient light the native
ambient light (no default lights: without lights, nothing is shaded).

Point clouds become unlit quads of whole pixels facing the camera, one mesh per
colour.

What the native renderer cannot draw yet raises :class:`.CapabilityError`:
images, camera background images, colour fields, colors that vary across a mesh
triangle, mobjects fixed in frame or in orientation, and filled paths that do not
lie in a plane.
"""

from __future__ import annotations

import dataclasses
import enum
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import quaternion

import manim._native as native
from manim.material import Pbr
from manim.renderer._lighting import linear_to_srgb
from manim.renderer._mesh import NormalAccumulator
from manim.renderer._paint import lit_color
from manim.renderer._view import eye
from manim.renderer.protocol import CapabilityError
from manim.renderer.snapshot import (
    RCameraView,
    RColorField,
    RImage,
    RLinearGradient,
    RMesh,
    RPath,
    RPoints,
    RSolid,
    placed_points,
)
from manim.utils.transform import Transform

if TYPE_CHECKING:
    from manim.renderer.protocol import CameraState, LightState, RenderConfig
    from manim.renderer.snapshot import RNode, RPaint, Stroke

__all__ = ["CapabilityError", "Converter", "NativeOptions", "native_config"]

ROOT_UID = 1 << 62
"""The uid of the group that holds a frame's nodes."""
BACKGROUND_STROKE_UID = 1 << 61
"""Added to a mobject's uid for the shape of its background stroke."""
FACE_OUTLINES_UID = 1 << 60
"""Added to a mesh's uid for the curves of its face outlines."""
LIGHTS_UID = 1 << 59
"""Added to a light's index in the frame for its native light's uid."""
PART_SHIFT = 32
"""The ``i``-th part of a mobject (a colour of a mesh) adds ``i << PART_SHIFT``
to its uid; mobject uids stay far below it."""
PLANE_TOLERANCE = 1e-9
"""Relative distance from a plane below which a path counts as flat."""
CAMERA_DISTANCE = 11.0
"""How far in front of the frame a flat view's camera sits (Manim's default)."""

_NO_COLOR = np.zeros((1, 4))
_NO_COLOR.flags.writeable = False


# -- the config -------------------------------------------------------------------


class ToneMap(enum.Enum):
    """How the native renderer maps lit 3D colours to the screen (the
    TONE_MAP_* values of its shaders).
    """

    NONE = 0
    PBR_NEUTRAL = 1
    ACES = 2
    AGX = 3
    REINHARD = 4


class ShadowMethod(enum.Enum):
    PCSS = "pcss"
    PCF = "pcf"


@dataclasses.dataclass(frozen=True, slots=True)
class NativeOptions:
    """The native renderer's own options, fixed for a renderer (see
    :class:`.WgpuRenderer`). Every field is part of the play cache identity.
    """

    gpu: str = "high-performance"
    gpu_memory: str = "compact"
    msaa_samples: int = 4
    exposure: float = 1.0
    tone_map: ToneMap = ToneMap.PBR_NEUTRAL
    shadows: bool = True
    shadow_resolution: int = 2048
    shadow_softness: float = 1.0
    shadow_samples: int = 16
    shadow_method: ShadowMethod = ShadowMethod.PCSS
    layer_depth_step: float = 2e-7


@dataclasses.dataclass(frozen=True, slots=True)
class _NativeCamera:
    """The native renderer's camera: placed by a transform, looking along -z."""

    transform: Transform
    frame_height: float
    field_of_view: float | None = None
    near: float = 0.1
    far: float = 100.0
    focus_distance: float = CAMERA_DISTANCE
    aperture: float = 0.0


@dataclasses.dataclass(frozen=True, slots=True)
class _NativeView:
    """One camera view of a frame: the picture of ``camera`` on the shape ``uid``."""

    uid: int
    camera: _NativeCamera
    width: float
    height: float


@dataclasses.dataclass(frozen=True, slots=True)
class _NativeConfig:
    """What the native renderer reads next to the tree (``native/src/python``)."""

    pixel_width: int
    pixel_height: int
    background_rgba: tuple[float, float, float, float]
    camera: _NativeCamera
    camera_views: tuple[_NativeView, ...]
    options: NativeOptions
    #: The frame's ambient light, as a colour (linear RGB, see
    #: :attr:`.RenderConfig.ambient`) of intensity 1.
    ambient_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ambient_intensity: float = 1.0
    #: The frame's lights are its own: no native default lights.
    default_lights: bool = False
    hide_camera_views: bool = False
    view_aspect: float | None = None
    time: float = 0.0
    jitter: tuple[float, float] = (0.0, 0.0)
    shadow_share: int = 1
    shadow_index: int = 0

    def __getattr__(self, name: str) -> Any:
        # The renderer's options are read like the frame's fields.
        return getattr(self.options, name)


def native_camera(state: CameraState) -> _NativeCamera:
    """The native renderer's camera for a :class:`.CameraState`.

    A flat view is orthographic, ``frame_height`` high. A perspective state
    (:class:`.ThreeDCamera`) rotates the scene about the frame center and
    projects it towards a viewer ``focal_distance`` in front of the frame (see
    :func:`manim.renderer._view.project_points`): a perspective camera there,
    which shows ``frame_height / zoom`` at the frame center.
    """
    center = np.asarray(state.center, dtype=float)
    if state.focal_distance is None:
        return _NativeCamera(
            transform=Transform(position=tuple(center + (0.0, 0.0, CAMERA_DISTANCE))),
            frame_height=float(state.frame_height),
        )
    focal_distance = float(state.focal_distance)
    shown_height = float(state.frame_height) / float(state.zoom)
    to_world = np.asarray(state.rotation, dtype=float).T
    position = center + to_world @ np.array([0.0, 0.0, focal_distance])
    return _NativeCamera(
        transform=Transform(
            position=tuple(position), rotation=quaternion.from_rotation_matrix(to_world)
        ),
        frame_height=shown_height,
        field_of_view=2 * float(np.arctan(shown_height / 2 / focal_distance)),
        far=max(100.0, 10 * focal_distance),
        focus_distance=focal_distance,
    )


def native_config(
    config: RenderConfig,
    options: NativeOptions,
    view_shapes: dict[int, tuple[int, float, float]],
) -> _NativeConfig:
    """The native config of a frame; ``view_shapes`` are its camera views' shapes
    (by uid: the shown camera's id, width and height, see :meth:`Converter.root`).

    A copy of a view shows the same camera's picture, so every shape gets the
    view of its camera.
    """
    if config.background_image is not None:
        raise CapabilityError(
            "The wgpu renderer cannot draw a camera background image."
        )
    r, g, b = config.background_color.to_rgb()
    cameras = {
        view.camera_id: native_camera(view.config.camera)
        for view in config.camera_views
    }
    views = tuple(
        _NativeView(uid, cameras[camera_id], width, height)
        for uid, (camera_id, width, height) in view_shapes.items()
        if camera_id in cameras
    )
    ambient = np.clip(np.asarray(config.ambient, dtype=float), 0, None)
    return _NativeConfig(
        ambient_rgb=_vec3(linear_to_srgb(ambient)),
        pixel_width=config.pixel_width,
        pixel_height=config.pixel_height,
        background_rgba=(
            float(r),
            float(g),
            float(b),
            float(config.background_opacity),
        ),
        camera=native_camera(config.camera),
        camera_views=views,
        options=options,
    )


# -- the nodes --------------------------------------------------------------------


class Converter:
    """Turns the snapshots of a scene's frames into native render objects, and
    keeps those of each snapshot while its field versions stay the same.

    Entries live for two frames: what a frame did not show again is dropped
    after the next one.
    """

    def __init__(self) -> None:
        self._current: dict[int, tuple[Any, list[Any], tuple[float, float] | None]] = {}
        self._previous: dict[
            int, tuple[Any, list[Any], tuple[float, float] | None]
        ] = {}
        #: The native fill and strokes of each path, by uid, with the versions of
        #: the fields they are made from: kept while those stay the same, when
        #: only the points change (a moving mobject).
        self._styles: dict[int, tuple[Any, Any]] = {}
        #: The normal accumulator of each mesh, by uid, while its triangles stay:
        #: a moving mesh gets new points (and normals) every frame. Temporary,
        #: see :class:`.NormalAccumulator`.
        self._accumulators: dict[int, NormalAccumulator] = {}

    def root(
        self, nodes: Sequence[RNode], config: RenderConfig
    ) -> tuple[native.RGroup, dict[int, tuple[int, float, float]]]:
        """The tree of a frame's nodes and lights, and its camera views' shapes:
        by uid, the shown camera's id and the shape's width and height.
        """
        self._lighting = (eye(config.camera), config.lights, config.ambient)
        self._points_view = _PointsView.of(config)
        self._previous, self._current = self._current, {}
        if len(self._styles) > 2 * len(nodes) + 64:
            # Drop the styles of mobjects no longer drawn.
            shown = {node.uid for node in nodes} | self._previous.keys()
            self._styles = {
                uid: kept for uid, kept in self._styles.items() if uid in shown
            }
            self._accumulators = {
                uid: kept for uid, kept in self._accumulators.items() if uid in shown
            }
        children: list[Any] = []
        view_shapes: dict[int, tuple[int, float, float]] = {}
        for node in nodes:
            made, size = self._of(node)
            children += made
            if size is not None:
                camera_id = node.payload.camera_id  # type: ignore[union-attr]
                view_shapes[node.uid] = (camera_id, *size)
        children += [_light(index, light) for index, light in enumerate(config.lights)]
        return native.RGroup(uid=ROOT_UID, children=children), view_shapes

    def _of(self, node: RNode) -> tuple[list[Any], tuple[float, float] | None]:
        key = _key(node)
        if isinstance(node.payload, RPoints):
            # Point clouds are drawn as pixel-sized quads facing the camera.
            view = self._points_view
            key = (key, view)
            entry = self._previous.get(node.uid) or self._current.get(node.uid)
            if entry is not None and entry[0] == key:
                self._current[node.uid] = entry
                return entry[1], entry[2]
            if node.placement is not None:
                raise CapabilityError(
                    "The wgpu renderer cannot draw mobjects fixed in frame or in "
                    "orientation."
                )
            made = _points_nodes(node.uid, node.payload, view)
            self._current[node.uid] = (key, made, None)
            return made, None
        lit = _lit(node, *self._lighting)
        if lit is not None:
            # Lit paths depend on the lights and the camera, not only on the node.
            key = (key, tuple(lit))
        entry = self._previous.get(node.uid) or self._current.get(node.uid)
        if entry is not None and entry[0] == key:
            self._current[node.uid] = entry
            return entry[1], entry[2]
        made, view_frame = _nodes(node, self._styles, lit, self._accumulators)
        self._current[node.uid] = (key, made, view_frame)
        return made, view_frame


def _key(node: RNode) -> Any:
    """What the native objects of a node are made from: its payload's type and
    field versions (the versions are a fresh dict per snapshot, so compare it).
    """
    return type(node.payload), node.versions


def _lit(
    node: RNode,
    eye_point: np.ndarray,
    lights: Sequence[LightState],
    ambient: Sequence[float],
) -> np.ndarray | None:
    """The one colour of a lit path's fill, as the other renderers draw it."""
    if not isinstance(node.payload, RPath):
        return None
    return lit_color(node, eye_point, lights, ambient)


def _light(index: int, light: LightState) -> native.RPointLight:
    """A native point light for one of the frame's lights: the same units
    (candela, inverse square falloff); the native colour is sRGB.
    """
    rgb = linear_to_srgb(np.clip(np.asarray(light.rgb, dtype=float), 0, None))
    return native.RPointLight(
        Transform(position=_vec3(light.position)),
        uid=LIGHTS_UID + index,
        color=tuple(float(c) for c in rgb),
        intensity=float(light.intensity),
        cast_shadows=False,
    )


def _nodes(
    node: RNode,
    styles: dict[int, tuple[Any, Any]],
    lit: np.ndarray | None = None,
    accumulators: dict[int, NormalAccumulator] | None = None,
) -> tuple[list[Any], tuple[float, float] | None]:
    if node.placement is not None:
        raise CapabilityError(
            "The wgpu renderer cannot draw mobjects fixed in frame or in orientation."
        )
    payload = node.payload
    if isinstance(payload, RPath):
        style = _Style(payload, lit) if lit is not None else _style(node, styles)
        return _path_nodes(node.uid, payload, style), None
    if isinstance(payload, RMesh):
        if node.transform is not None:
            # Placed here for now; passing the transform to the native node (and
            # keeping its mesh) is the next step.
            payload = payload._replace(
                points=placed_points(payload.points, node.transform)
            )
        return _mesh_nodes(node.uid, payload, accumulators), None
    if isinstance(payload, RCameraView):
        shape, size = _view_node(node.uid, payload)
        return [shape], size
    if isinstance(payload, RImage):
        raise CapabilityError("The wgpu renderer cannot draw images yet.")
    raise TypeError(f"Unknown render snapshot payload {type(payload).__name__}.")


# -- paths ------------------------------------------------------------------------

_STYLE_SLOTS = ("fill", "stroke", "background_stroke")
"""The slots a path's native fill and strokes are made from."""


def _style_key(node: RNode) -> tuple[Any, ...]:
    """What a path's native style depends on: the colours of solid paints (so a
    moving mobject keeps its native fill and strokes), and the slot version of
    other paints (a gradient's stops are spread over the points, so they follow
    the geometry too).
    """
    path: RPath = node.payload  # type: ignore[assignment]
    strokes = (path.stroke, path.background_stroke)
    paints = (path.fill, *(None if s is None else s.paint for s in strokes))
    key: list[Any] = []
    for slot, paint in zip(_STYLE_SLOTS, paints, strict=True):
        if paint is None or isinstance(paint, RSolid):
            key.append(None if paint is None else tuple(paint.rgba))
        else:
            key.append(node.versions.get(slot, 0))
    key.extend(
        None if stroke is None else (stroke.width, stroke.joint, stroke.cap)
        for stroke in strokes
    )
    return tuple(key)


class _Style:
    """The native fill, stroke and background stroke of a path; ``lit`` is the
    one colour of a lit path's fill.
    """

    __slots__ = ("background", "fill", "filled", "stroke")

    def __init__(self, path: RPath, lit: np.ndarray | None = None) -> None:
        points = np.asarray(path.points, dtype=float)
        points = points[: len(points) // 4 * 4]
        fill = _colours(path.fill if lit is None else RSolid(lit), points)
        self.fill = native.Fill(color=fill[:, :3], opacity=fill[:, 3])
        self.filled = bool(np.any(fill[:, 3] > 0))
        self.stroke = _stroke(path.stroke, points)
        background = path.background_stroke
        self.background = (
            _stroke(background, points)
            if background is not None and background.width > 0
            else None
        )


def _style(node: RNode, styles: dict[int, tuple[Any, Any]]) -> _Style:
    """The native style of a path node, kept while its style fields keep their
    versions: native values keep their versions, so the native renderer keeps
    what it built from them.
    """
    key = _style_key(node)
    kept = styles.get(node.uid)
    if kept is not None and kept[0] == key:
        return kept[1]  # type: ignore[no-any-return]
    style = _Style(node.payload)  # type: ignore[arg-type]
    styles[node.uid] = (key, style)
    return style


def _path_nodes(uid: int, path: RPath, style: _Style) -> list[Any]:
    points = np.asarray(path.points, dtype=float)
    # Whole cubic curves only (four points each), as the Cairo renderer draws.
    points = points[: len(points) // 4 * 4]
    if len(points) == 0:
        return []
    stroke, background, filled = style.stroke, style.background, style.filled
    plane = _plane(points)
    if plane is None:
        if filled:
            raise CapabilityError(
                "The wgpu renderer cannot fill a path that does not lie in a plane."
            )
        nodes = [native.RCurve3D(uid=uid, points=points, stroke=stroke)]
        if background is not None:
            nodes.insert(
                0,
                native.RCurve3D(
                    uid=uid + BACKGROUND_STROKE_UID, points=points, stroke=background
                ),
            )
        return nodes
    transform, local = plane
    nodes = [
        native.RShape2D(
            transform, uid=uid, points=local, fill=style.fill, stroke=stroke
        )
    ]
    if background is not None:
        # The background stroke is drawn under the fill.
        nodes.insert(
            0,
            native.RShape2D(
                transform,
                uid=uid + BACKGROUND_STROKE_UID,
                points=local,
                stroke=background,
            ),
        )
    return nodes


def _colours(paint: RPaint, points: np.ndarray) -> np.ndarray:
    """A paint as native colours: one RGBA colour, or one per point of the path
    (a gradient's stops at the points' positions along it, as the other
    renderers draw it between its start and end).
    """
    if isinstance(paint, RSolid):
        return np.asarray(paint.rgba, dtype=float).reshape(1, 4)
    if isinstance(paint, RColorField):
        raise CapabilityError("The wgpu renderer cannot draw colour fields yet.")
    if isinstance(paint, RLinearGradient):
        stops = np.asarray(paint.rgbas, dtype=float)
        if len(stops) == 1 or len(points) == 0:
            return stops[:1]
        start, end = np.asarray(paint.start, float), np.asarray(paint.end, float)
        along = end - start
        length2 = float(along @ along)
        t = (
            np.zeros(len(points))
            if length2 == 0
            else (points - start) @ along / length2
        )
        positions = np.linspace(0, 1, len(stops))
        return np.stack(
            [np.interp(np.clip(t, 0, 1), positions, stops[:, i]) for i in range(4)],
            axis=1,
        )
    raise TypeError(f"Unknown paint {type(paint).__name__}.")


def _stroke(stroke: Stroke, points: np.ndarray) -> native.Stroke:
    rgbas = _colours(stroke.paint, points)
    return native.Stroke(
        color=rgbas[:, :3],
        opacity=rgbas[:, 3],
        width=float(stroke.width),
        joint=stroke.joint.value,
        cap=stroke.cap.value,
    )


def _plane(points: np.ndarray) -> tuple[Transform, np.ndarray] | None:
    """Where the points lie in a plane: the plane's placement and the points in
    its local XY coordinates; None when they do not lie in one.
    """
    z = points[:, 2]
    z0 = z[0]
    if (z == z0).all():  # the common case: in a plane z = const
        return Transform(position=(0.0, 0.0, float(z0))), points[:, :2]
    spread = float(np.ptp(points, axis=0).max())
    if float(np.ptp(z)) <= PLANE_TOLERANCE * max(spread, 1.0):
        return Transform(position=(0.0, 0.0, float(z0))), points[:, :2]
    center = points.mean(axis=0)
    _, singular, axes = np.linalg.svd(points - center, full_matrices=False)
    if singular[2] > PLANE_TOLERANCE * max(singular[0], 1.0):
        return None
    u, v = axes[0], axes[1]
    w = np.cross(u, v)
    rotation = quaternion.from_rotation_matrix(np.column_stack([u, v, w]))
    local = (points - center) @ np.column_stack([u, v])
    return Transform(position=tuple(center), rotation=rotation), local


# -- meshes -----------------------------------------------------------------------


def _mesh_nodes(
    uid: int,
    mesh: RMesh,
    accumulators: dict[int, NormalAccumulator] | None = None,
) -> list[Any]:
    """One RShape3D per colour of the mesh (a material has one colour), and the
    outlines of its faces.
    """
    rgbas = np.asarray(mesh.rgbas, dtype=float)
    points = np.asarray(mesh.points, dtype=float)
    triangles = np.asarray(mesh.triangles, dtype=np.int64)
    if len(points) == 0 or len(triangles) == 0:
        return []
    accumulator = None if accumulators is None else accumulators.get(uid)
    if accumulator is None or not accumulator.fits(mesh.points, mesh.triangles):
        accumulator = NormalAccumulator(points, mesh.triangles)
        if accumulators is not None:
            accumulators[uid] = accumulator
    normals = accumulator.normals(points)
    has_texture = mesh.texture.size > 0 and len(mesh.uvs) == len(points)
    uvs = np.asarray(mesh.uvs, dtype=float) if has_texture else None
    texture = native.Texture(np.asarray(mesh.texture)) if has_texture else None
    parts = (
        [(rgbas[0], triangles)]
        if len(rgbas) == 1
        else _triangles_by_colour(rgbas, triangles)
    )
    nodes: list[Any] = []
    pbr = mesh.material if isinstance(mesh.material, Pbr) else None
    for index, (rgba, part) in enumerate(parts):
        data = native.MeshData(points, part.ravel(), normals, uvs=uvs)
        if pbr is None:
            # Unlit: the base colour as emitted light only.
            material = native.PbrMaterial(
                base_color=(0.0, 0.0, 0.0),
                opacity=float(rgba[3]),
                emissive=rgba[:3],
                base_color_texture=texture,
            )
        else:
            material = native.PbrMaterial(
                base_color=rgba[:3],
                opacity=float(rgba[3]),
                roughness=float(pbr.roughness),
                metallic=float(pbr.metallic),
                emissive=tuple(
                    float(c) for c in linear_to_srgb(np.asarray(pbr.emissive))
                ),
                base_color_texture=texture,
            )
        nodes.append(
            native.RShape3D(
                uid=uid + (index << PART_SHIFT), mesh=data, material=material
            )
        )
    if mesh.stroke_width > 0:
        nodes += _face_outlines(uid, mesh, points)
    return nodes


def _triangles_by_colour(
    rgbas: np.ndarray, triangles: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The triangles of a mesh with a colour per vertex, grouped by colour; each
    triangle's three vertices must have the same colour (as on the faces of a
    checkerboard surface).
    """
    corner_colours = rgbas[triangles]
    if not np.all(corner_colours == corner_colours[:, :1]):
        raise CapabilityError(
            "The wgpu renderer cannot draw colours that vary across a triangle yet."
        )
    colours, which = np.unique(corner_colours[:, 0], axis=0, return_inverse=True)
    return [(colour, triangles[which == i]) for i, colour in enumerate(colours)]


def _face_outlines(uid: int, mesh: RMesh, points: np.ndarray) -> list[Any]:
    """The outlines of the mesh's faces, each a closed path of straight curves:
    one RCurve3D per outline colour (one for all faces, or one per face).
    """
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return []
    starts = points[faces]
    ends = points[np.roll(faces, -1, axis=1)]
    curves = np.stack(
        [starts, starts + (ends - starts) / 3, starts + 2 * (ends - starts) / 3, ends],
        axis=2,
    )
    stroke_rgbas = np.asarray(mesh.stroke_rgbas, dtype=float)
    if len(stroke_rgbas) == 1:
        parts = [(stroke_rgbas[0], curves)]
    else:
        colours, which = np.unique(stroke_rgbas, axis=0, return_inverse=True)
        parts = [(colour, curves[which == i]) for i, colour in enumerate(colours)]
    return [
        native.RCurve3D(
            uid=uid + FACE_OUTLINES_UID + (index << PART_SHIFT),
            points=part.reshape(-1, 3),
            stroke=native.Stroke(
                color=rgba[:3], opacity=rgba[3], width=float(mesh.stroke_width)
            ),
        )
        for index, (rgba, part) in enumerate(parts)
    ]


# -- point clouds -----------------------------------------------------------------


def _vec3(values: Any) -> tuple[float, float, float]:
    x, y, z = (float(c) for c in values)
    return x, y, z


@dataclasses.dataclass(frozen=True, slots=True)
class _PointsView:
    """What the quads of a point cloud depend on besides the cloud: the size of a
    pixel in scene units at the frame's centre, the factor that turns a cloud's
    ``stroke_width`` into whole pixels, and the camera's screen axes (the quads
    face the camera).
    """

    pixel: float
    thickness: float
    right: tuple[float, float, float]
    up: tuple[float, float, float]
    #: Under a flat camera, squares are snapped to the pixel grid (as OpenGL
    #: draws points): the frame's centre and size in pixels; ``None`` otherwise.
    grid: tuple[tuple[float, float, float], int, int] | None = None

    @classmethod
    def of(cls, config: RenderConfig) -> _PointsView:
        camera = config.camera
        rotation = np.asarray(camera.rotation, dtype=float)
        height = float(camera.frame_height) / float(getattr(camera, "zoom", 1.0) or 1)
        reference = sum(config.reference_pixel_size)
        flat = camera.focal_distance is None
        return cls(
            pixel=height / config.pixel_height,
            thickness=reference / (config.pixel_width + config.pixel_height),
            right=_vec3(rotation[0]),
            up=_vec3(rotation[1]),
            grid=(
                (_vec3(camera.center), config.pixel_width, config.pixel_height)
                if flat
                else None
            ),
        )

    def snapped(self, points: np.ndarray, pixels: int) -> np.ndarray:
        """``points`` moved so that squares ``pixels`` wide around them cover whole
        pixels (flat cameras only).
        """
        if self.grid is None:
            return points
        centre, width, height = self.grid
        offset = points - np.asarray(centre)
        right, up = np.asarray(self.right), np.asarray(self.up)
        x = offset @ right / self.pixel + width / 2
        y = offset @ up / self.pixel + height / 2
        dx = np.round(x - pixels / 2) + pixels / 2 - x
        dy = np.round(y - pixels / 2) + pixels / 2 - y
        return points + (dx[:, None] * right + dy[:, None] * up) * self.pixel


#: Uid offset of the quad meshes of a point cloud, one per colour.
POINTS_UID = 1 << 58
#: More distinct colours than this are rounded to fewer (16 levels a channel).
MAX_POINT_COLOURS = 256


def _points_nodes(uid: int, cloud: RPoints, view: _PointsView) -> list[Any]:
    """A point cloud as unlit quads facing the camera, one mesh per colour.

    Points are squares of whole pixels, as the OpenGL renderer draws them:
    ``max(1, int(1 + (stroke_width - 1) * reference / size))`` pixels, measured at
    the frame's centre (under a perspective camera, nearer points are drawn the
    same size in scene units, so a little larger on screen).
    """
    points = np.asarray(cloud.points, dtype=float)
    if len(points) == 0:
        return []
    rgbas = np.asarray(cloud.rgbas, dtype=float)
    if len(rgbas) != len(points) and len(rgbas) != 1:
        rgbas = np.resize(rgbas, (len(points), 4))
    pixels = max(1, int(1 + (float(cloud.stroke_width) - 1) * view.thickness))
    half = 0.5 * pixels * view.pixel
    right = np.asarray(view.right) * half
    up = np.asarray(view.up) * half
    corners = np.array([-right - up, right - up, right + up, -right + up])
    levels = 255
    keys = np.round(rgbas * levels).astype(np.int64)
    if len(keys) == 1 or (keys == keys[0]).all():
        # One colour (the common case): no grouping needed.
        colours, which = keys[:1], np.zeros(len(points), dtype=np.int64)
    else:
        colours, which = np.unique(keys, axis=0, return_inverse=True)
    if len(colours) > MAX_POINT_COLOURS:
        levels = 15
        keys = np.round(rgbas * levels).astype(np.int64)
        colours, which = np.unique(keys, axis=0, return_inverse=True)
    which = which.reshape(-1)
    nodes = []
    for index, colour in enumerate(colours):
        rgba = colour / levels
        if rgba[3] <= 0:
            continue
        group = view.snapped(points[which == index], pixels)
        count = len(group)
        vertices = (group[:, None, :] + corners[None]).reshape(-1, 3)
        base = 4 * np.arange(count)[:, None]
        triangles = (base + [0, 1, 2, 0, 2, 3]).ravel()
        normal = np.cross(view.right, view.up)
        mesh = native.MeshData(vertices, triangles, np.tile(normal, (len(vertices), 1)))
        material = native.PbrMaterial(
            base_color=(0.0, 0.0, 0.0),
            opacity=float(rgba[3]),
            emissive=tuple(float(c) for c in rgba[:3]),
        )
        nodes.append(
            native.RShape3D(
                uid=uid + POINTS_UID + (index << PART_SHIFT),
                mesh=mesh,
                material=material,
                cast_shadows=False,
            )
        )
    return nodes


# -- camera views -----------------------------------------------------------------


def _view_node(uid: int, view: RCameraView) -> tuple[Any, tuple[float, float]]:
    """The shape a camera view's picture is shown on, and its width and height.

    The view's points are the corners of its rectangle: upper left, upper
    right, lower left, lower right.
    """
    upper_left, upper_right, lower_left, _ = np.asarray(view.points, dtype=float)
    across = upper_right - upper_left
    down = lower_left - upper_left
    width = float(np.linalg.norm(across))
    height = float(np.linalg.norm(down))
    u = across / width
    v = -down / height
    rotation = quaternion.from_rotation_matrix(np.column_stack([u, v, np.cross(u, v)]))
    center = np.asarray(view.points, dtype=float).mean(axis=0)
    x, y = width / 2, height / 2
    corners = [(-x, -y), (x, -y), (x, y), (-x, y)]
    points = []
    for index in range(4):
        a, b = np.array(corners[index]), np.array(corners[(index + 1) % 4])
        points += [a, a + (b - a) / 3, a + 2 * (b - a) / 3, b]
    shape = native.RShape2D(
        Transform(position=tuple(center), rotation=rotation),
        uid=uid,
        points=np.array(points),
        fill=native.Fill(color=[1.0, 1.0, 1.0], opacity=1.0),
        stroke=native.Stroke(width=0.0),
    )
    return shape, (width, height)
