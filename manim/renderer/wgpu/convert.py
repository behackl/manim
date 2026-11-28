"""Render snapshots (:mod:`manim.renderer.snapshot`) as the native renderer's
render objects (``manim._native``), and a :class:`.RenderConfig` as its config.

The native renderer keeps what it built from a value while the value's
``version`` holds, and a new native value gets a new version. So the native
objects made for a snapshot are kept while the snapshot's field versions stay
the same (:class:`Converter`): an unchanged mobject gives the very same native
objects, which the native resolver skips (it compares them by identity).

Paints (:mod:`manim.appearance.paint`) become native fills and strokes: one color, or a
gradient's stops spread over the path's points. Lit paths (:class:`.PbrMaterial`) are
drawn with the lit stop colors the other renderers give them (:func:`.lit_color`).
Meshes get a native PBR material from their own; the frame's lights become
native point lights in the same units, and its ambient light the native
ambient light (no default lights: without lights, nothing is shaded).

Point clouds become native point clouds: unlit squares of whole pixels, drawn
with the shapes in painter's order. A cloud's points are sent once; moving it
sends only its transform (:attr:`.RNode.transform`).

What the native renderer cannot draw yet raises :class:`.CapabilityError`:
images, camera background images, color fields, colors that vary across a mesh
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

from . import wire

try:
    import manim._native as _native_module
except ImportError:  # no native module (a browser): packets only
    _native_module = wire

#: The module whose classes the converter builds: ``manim._native`` (objects
#: handed to the native renderer) or :mod:`.wire` (sent as packets). Set by
#: :meth:`Converter.root` for the converter at work (prototype).
native: Any = _native_module
from manim.renderer._lighting import is_lit, linear_to_srgb
from manim.renderer._mesh import NormalAccumulator
from manim.renderer._paint import lit_color
from manim.renderer.protocol import CapabilityError
from manim.renderer.snapshot import (
    FacingCamera,
    RCameraView,
    RColorField,
    RImage,
    RLinearGradient,
    RMesh,
    RPath,
    RPointCloud,
    RPoints,
    RSolidColor,
    placed_points,
)
from manim.renderer.wgpu.effects import Effect
from manim.utils.transform import Transform

if TYPE_CHECKING:
    from manim.renderer.protocol import CameraState, LightState, RenderConfig
    from manim.renderer.snapshot import RNode, RPaint, RStroke

__all__ = ["CapabilityError", "Converter", "NativeOptions", "native_config"]

ROOT_UID = 1 << 62
"""The uid of the group that holds a frame's nodes."""
OVERLAY_UID = ROOT_UID + 1
"""The uid of the group that holds a frame's nodes fixed in the frame."""
BACKGROUND_STROKE_UID = 1 << 61
"""Added to a mobject's uid for the shape of its background stroke."""
FACE_OUTLINES_UID = 1 << 60
"""Added to a mesh's uid for the curves of its face outlines."""
LIGHTS_UID = 1 << 59
"""Added to a light's index in the frame for its native light's uid."""
PART_SHIFT = 32
"""The ``i``-th part of a mobject (a color of a mesh) adds ``i << PART_SHIFT``
to its uid; mobject uids stay far below it."""
PLANE_TOLERANCE = 1e-9
"""Relative distance from a plane below which a path counts as flat."""
CAMERA_DISTANCE = 11.0
"""How far in front of the frame a flat view's camera sits (Manim's default)."""

_NO_COLOR = np.zeros((1, 4))
_NO_COLOR.flags.writeable = False


# -- the config -------------------------------------------------------------------


class ToneMap(enum.Enum):
    """How the native renderer maps lit 3D colors to the screen (the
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
    #: The image effects, in chain order (:mod:`manim.renderer.wgpu.effects`):
    #: bloom and shader effects.
    effects: tuple[Effect, ...] = ()

    def __post_init__(self) -> None:
        effects = tuple(self.effects)
        for effect in effects:
            if not isinstance(effect, Effect):
                raise TypeError(f"not an effect: {effect!r}")
        object.__setattr__(self, "effects", effects)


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
    #: The frame's ambient light, as a color (linear RGB, see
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

    @property
    def effect_chain(self) -> list[tuple]:
        """The options' effects as the native renderer reads them."""
        return [effect.native() for effect in self.options.effects]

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


def _frame_camera(config: RenderConfig) -> CameraState:
    """The camera mobjects fixed in the frame are seen by: flat, centred at the
    origin, as wide as the scene's default frame (as large as the frame under a
    3D camera), as the OpenGL renderer draws them.
    """
    camera = config.camera
    if camera.focal_distance is not None:
        width, height = float(camera.frame_width), float(camera.frame_height)
    else:
        width = float(camera.default_frame_width)
        height = width * config.pixel_height / config.pixel_width
    return dataclasses.replace(
        camera,
        center=np.zeros(3),
        rotation=np.identity(3),
        frame_width=width,
        frame_height=height,
        focal_distance=None,
        zoom=1.0,
    )


def native_config(
    config: RenderConfig,
    options: NativeOptions,
    view_shapes: dict[int, tuple[int, float, float]],
) -> _NativeConfig:
    """The native config of a frame; ``view_shapes`` are its camera views' shapes
    (by node uid: the uid of the view whose picture it shows, its width and
    height, see :meth:`Converter.root`).

    A copy of a view shows that view's picture (the frame builder says which), so
    every shape gets the camera of its view.
    """
    if config.background_image is not None:
        raise CapabilityError(
            "The wgpu renderer cannot draw a camera background image."
        )
    r, g, b = config.background_color.to_rgb()
    cameras = {
        view.uid: native_camera(view.config.camera) for view in config.camera_views
    }
    views = tuple(
        _NativeView(uid, cameras[view_uid], width, height)
        for uid, (view_uid, width, height) in view_shapes.items()
        if view_uid in cameras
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

    def __init__(self, objects: Any = None) -> None:
        #: What the native render objects are built with (see ``native``).
        self.objects = _native_module if objects is None else objects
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
        #: The last frame's mobjects fixed in the frame (see :meth:`root`).
        self.overlay: tuple[Any, Any] | None = None

    def root(
        self, nodes: Sequence[RNode], config: RenderConfig
    ) -> tuple[native.RGroup, dict[int, tuple[int, float, float]]]:
        """The tree of a frame's nodes and lights, and its camera views' shapes:
        by uid, the uid of the view whose picture it shows and the shape's width
        and height.
        """
        global native
        native = self.objects
        self._lighting = (config.camera, config.lights, config.ambient)
        self._point_config = config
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
        fixed: list[Any] = []
        view_shapes: dict[int, tuple[int, float, float]] = {}
        for node in nodes:
            made, size = self._of(node)
            (fixed if node.is_fixed_in_frame else children).extend(made)
            if size is not None:
                view_uid = node.payload.view_uid  # type: ignore[union-attr]
                view_shapes[node.uid] = (view_uid, *size)
        children += [_light(index, light) for index, light in enumerate(config.lights)]
        #: Mobjects fixed in the frame: their tree and the camera that sees them,
        #: drawn over the frame (see :meth:`.WgpuRenderer.render`); ``None``
        #: without any.
        self.overlay = (
            (
                native.RGroup(uid=OVERLAY_UID, children=fixed),
                native_camera(_frame_camera(config)),
            )
            if fixed
            else None
        )
        return native.RGroup(uid=ROOT_UID, children=children), view_shapes

    def _of(self, node: RNode) -> tuple[list[Any], tuple[float, float] | None]:
        key = _key(node)
        if isinstance(node.payload, RPointCloud):
            return self._cloud(node), None
        if isinstance(node.payload, RPoints):
            return self._points(node), None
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

    def _points(self, node: RNode) -> list[Any]:
        """A point cloud as a native one, made from its local points once and
        placed by the node's transform: a moving cloud sends only its transform.
        """
        if isinstance(node.placement, FacingCamera):
            raise CapabilityError(
                "The wgpu renderer cannot draw mobjects with a fixed orientation."
            )
        payload = node.payload
        assert isinstance(payload, RPoints)
        # Squares of whole pixels: their size is the frame's.
        size = _point_size(payload.stroke_width, self._point_config)
        versions = node.versions
        cloud_key = (
            versions.get("geometry"),
            versions.get("colors"),
            size,
        )
        key = (cloud_key, versions.get("transform"))
        entry = self._previous.get(node.uid) or self._current.get(node.uid)
        if entry is not None and entry[0] == key:
            self._current[node.uid] = entry
            return entry[1]
        cloud = entry[1][0] if entry is not None and entry[0][0] == cloud_key else None
        if cloud is None:
            cloud = _points_node(node.uid, payload, size)
        elif node.transform is None:
            # Its kept values, placed back where they were made.
            cloud = cloud.with_transform(Transform())
        if node.transform is not None:
            cloud = cloud.with_transform(np.asarray(node.transform, dtype=float))
        self._current[node.uid] = (key, [cloud], None)
        return [cloud]

    def _cloud(self, node: RNode) -> list[Any]:
        """A :class:`.PointCloud` as a native one. Its data (points, colors,
        sizes) is sent when it changes; a new look, opacity, shown range or
        placement makes a node sharing the data sent before.
        """
        if isinstance(node.placement, FacingCamera):
            raise CapabilityError(
                "The wgpu renderer cannot draw mobjects with a fixed orientation."
            )
        cloud = node.payload
        assert isinstance(cloud, RPointCloud)
        if cloud.look.density:
            raise CapabilityError(
                "The wgpu renderer does not draw density point clouds yet."
            )
        config = self._point_config
        pixel_scale = (config.pixel_width + config.pixel_height) / sum(
            config.reference_pixel_size
        )
        versions = node.versions
        data_key = (
            versions.get("geometry"),
            versions.get("colors"),
            versions.get("sizes"),
        )
        key = (
            data_key,
            versions.get("look"),
            versions.get("range"),
            versions.get("transform"),
            node.alpha,
            pixel_scale,
        )
        entry = self._previous.get(node.uid) or self._current.get(node.uid)
        if entry is not None and entry[0] == key:
            self._current[node.uid] = entry
            return entry[1]
        shared = entry[1][0] if entry is not None and entry[0][0] == data_key else None
        look = cloud.look
        made = native.RPointCloud(
            np.eye(4) if node.transform is None else np.asarray(node.transform, float),
            alpha=float(node.alpha),
            uid=node.uid,
            share=shared,
            positions=None if shared is not None else _f32(cloud.points),
            colors=(
                None
                if shared is not None
                else _f32(cloud.color if cloud.colors is None else cloud.colors)
            ),
            sizes=(
                None
                if shared is not None
                else _f32(cloud.size if cloud.sizes is None else cloud.sizes)
            ),
            shape=look.shape,
            size_units=look.size_units,
            pixel_scale=pixel_scale,
            min_pixels=look.min_pixels,
            max_pixels=look.max_pixels,
            blend=look.blend,
            outline_width=look.outline_width,
            outline_color=_f32(look.outline_color),
            glow=look.glow,
            start=cloud.start,
            stop=cloud.stop,
        )
        self._current[node.uid] = (key, [made], None)
        return [made]


def _f32(values: Any) -> np.ndarray:
    return np.ascontiguousarray(values, dtype=np.float32)


def _key(node: RNode) -> Any:
    """What the native objects of a node are made from: its payload's type and
    field versions (the versions are a fresh dict per snapshot, so compare it).
    """
    return type(node.payload), node.versions


def _lit(
    node: RNode,
    camera: CameraState,
    lights: Sequence[LightState],
    ambient: Sequence[float],
) -> np.ndarray | None:
    """The lit stop colors of a path's fill, as the other renderers draw them."""
    if not isinstance(node.payload, RPath):
        return None
    return lit_color(node, camera, lights, ambient, "wgpu")


def _light(index: int, light: LightState) -> native.RPointLight:
    """A native point light for one of the frame's lights: the same units
    (candela, inverse square falloff); the native color is sRGB.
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
    if isinstance(node.placement, FacingCamera):
        raise CapabilityError(
            "The wgpu renderer cannot draw mobjects with a fixed orientation."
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
    """What a path's native style depends on: the colors of solid paints (so a
    moving mobject keeps its native fill and strokes), and the slot version of
    other paints (a gradient's stops are spread over the points, so they follow
    the geometry too).
    """
    path: RPath = node.payload  # type: ignore[assignment]
    strokes = (path.stroke, path.background_stroke)
    paints = (path.fill, *(None if s is None else s.paint for s in strokes))
    key: list[Any] = []
    for slot, paint in zip(_STYLE_SLOTS, paints, strict=True):
        if paint is None or isinstance(paint, RSolidColor):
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
    lit stop colors of a lit path's fill (see :func:`.lit_color`).
    """

    __slots__ = ("background", "fill", "filled", "stroke")

    def __init__(self, path: RPath, lit: np.ndarray | None = None) -> None:
        points = np.asarray(path.points, dtype=float)
        points = points[: len(points) // 4 * 4]
        fill = _colors(path.fill if lit is None else _lit_paint(path.fill, lit), points)
        self.fill = native.Fill(color=fill[:, :3], opacity=fill[:, 3])
        self.filled = bool(np.any(fill[:, 3] > 0))
        self.stroke = _stroke(path.stroke, points)
        background = path.background_stroke
        self.background = (
            _stroke(background, points)
            if background is not None and background.width > 0
            else None
        )


def _lit_paint(paint: RPaint, lit: np.ndarray) -> RPaint:
    """``paint`` with its stops lit: a gradient keeps its line."""
    lit = np.asarray(lit, dtype=float).reshape(-1, 4)
    if isinstance(paint, RLinearGradient):
        return paint._replace(rgbas=lit)
    return RSolidColor(lit[0])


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


def _colors(paint: RPaint, points: np.ndarray) -> np.ndarray:
    """A paint as native colors: one RGBA color, or one per point of the path
    (a gradient's stops at the points' positions along it, as the other
    renderers draw it between its start and end).
    """
    if isinstance(paint, RSolidColor):
        return np.asarray(paint.rgba, dtype=float).reshape(1, 4)
    if isinstance(paint, RColorField):
        raise CapabilityError("The wgpu renderer cannot draw color fields yet.")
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
    raise CapabilityError(
        f"The wgpu renderer cannot draw the paint {type(paint).__name__}: it draws "
        "RSolidColor and RLinearGradient."
    )


def _stroke(stroke: RStroke, points: np.ndarray) -> native.Stroke:
    rgbas = _colors(stroke.paint, points)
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
    """One RShape3D per color of the mesh (a material has one color), and the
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
        else _triangles_by_color(rgbas, triangles)
    )
    nodes: list[Any] = []
    pbr = mesh.material if is_lit(mesh.material, "wgpu") else None
    for index, (rgba, part) in enumerate(parts):
        data = native.MeshData(points, part.ravel(), normals, uvs=uvs)
        if pbr is None:
            # UnlitMaterial: the base color as emitted light only.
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


def _triangles_by_color(
    rgbas: np.ndarray, triangles: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The triangles of a mesh with a color per vertex, grouped by color; each
    triangle's three vertices must have the same color (as on the faces of a
    checkerboard surface).
    """
    corner_colors = rgbas[triangles]
    if not np.all(corner_colors == corner_colors[:, :1]):
        raise CapabilityError(
            "The wgpu renderer cannot draw colors that vary across a triangle yet."
        )
    colors, which = np.unique(corner_colors[:, 0], axis=0, return_inverse=True)
    return [(color, triangles[which == i]) for i, color in enumerate(colors)]


def _face_outlines(uid: int, mesh: RMesh, points: np.ndarray) -> list[Any]:
    """The outlines of the mesh's faces, each a closed path of straight curves:
    one RCurve3D per outline color (one for all faces, or one per face).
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
        colors, which = np.unique(stroke_rgbas, axis=0, return_inverse=True)
        parts = [(color, curves[which == i]) for i, color in enumerate(colors)]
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


def _point_size(stroke_width: float, config: RenderConfig) -> float:
    """A point's width in whole pixels: ``stroke_width`` is meant at the reference
    size (as on the Cairo and OpenGL renderers).
    """
    reference = sum(config.reference_pixel_size)
    thickness = reference / (config.pixel_width + config.pixel_height)
    return float(max(1, int(1 + (float(stroke_width) - 1) * thickness)))


def _points_node(uid: int, cloud: RPoints, size: float) -> Any:
    """A point cloud as a native one: square points of whole pixels, drawn with
    the shapes in painter's order.
    """
    points = np.asarray(cloud.points, dtype=np.float32)
    rgbas = np.asarray(cloud.rgbas, dtype=np.float32)
    if len(rgbas) not in (1, len(points)):
        rgbas = np.resize(rgbas, (len(points), 4))
    if len(rgbas) > 1 and (rgbas == rgbas[0]).all():
        rgbas = rgbas[:1]
    return native.RPointCloud(
        uid=uid,
        positions=points,
        colors=rgbas,
        sizes=np.float32(size),
        shape="square",
        size_units="pixels",
    )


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
