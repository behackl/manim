"""What renderers draw: immutable snapshots of mobjects.

A renderer draws a list of :class:`RNode` snapshots instead of reading mobjects. Each
node holds one payload with the values to draw (a path, a point cloud, an image, the
view of another camera), how it is placed in the view, and what a renderer needs to
reuse work from earlier frames. The list is in drawing order (family order, sorted by
``z_index``; see :func:`~.extract`).

The ``R`` in the names stands for *render snapshot*: each ``R`` type holds the values
of one mobject or style type, resolved for drawing (``RPath`` for a
:class:`~.VMobject`, ``RSolidColor`` for a :class:`~.SolidColor` paint, and so on;
each class says which).
Values are resolved where a renderer would otherwise need the mobject: a gradient's
ends are points in the scene, not a direction relative to the mobject.

Each node also says how it is placed (:attr:`RNode.placement`):

- :class:`InScene`: in the scene, drawn through the camera.
- :class:`FixedInFrame`: drawn as if the camera were at its default position (see
  :meth:`.Mobject.fix_in_frame`).
- :class:`FacingCamera`: moves with a point of the scene, but is not rotated with it
  (see :meth:`.Mobject.fix_orientation`).

For reuse:

- :attr:`RNode.key`: equal keys mean the same drawing from the same view. A renderer
  may reuse whatever it made for a node with an equal key. ``None`` means that the
  node may change without its mobject's fields changing: such a node is drawn anew
  every time, and ``None`` never equals another key.
- :attr:`RNode.versions`: one version per part of the payload ("slot", listed with
  each payload type), for renderers that keep parts of a node (such as uploaded
  geometry) separately. An equal version of a slot means an interchangeable value;
  a value may get a new version without changing.

A renderer may also ignore both and draw everything every frame.

Meshes and point clouds are placed by :attr:`RNode.transform`: their payload's
points are where they were made, and the transform takes them to the scene. Moving
one changes only the transform (and the ``"transform"`` slot), so a renderer can keep
what it made from the points. A renderer must honour it: :func:`placed_points` gives
the placed points, for renderers that place points themselves. Other payloads have no
transform; their points are where they are drawn.

Payload arrays are the mobjects' field values: read-only, and shared, not copied
(see :mod:`manim.utils.versioned_fields`). The module imports no mobject module; snapshots
are made by :mod:`manim.renderer.extract`.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, NamedTuple, TypeAlias

import numpy as np

from manim.constants import STROKE_WIDTH_UNIT

if TYPE_CHECKING:
    import numpy.typing as npt
    from PIL.Image import Resampling

    from manim.appearance.material import Material
    from manim.appearance.paint import GridId
    from manim.constants import CapStyleType, LineJointType
    from manim.typing import (
        Face_Array,
        FloatRGBA,
        FloatRGBA_Array,
        PixelArray,
        Point3D,
        Point3D_Array,
        RGBAPixelArray,
        TriangleIndices_Array,
        UV_Array,
    )

__all__ = [
    "FacingCamera",
    "FixedInFrame",
    "InScene",
    "PointLook",

    "RPointLook",
    "Payload",
    "Placement",
    "RCameraView",
    "RColorField",
    "RImage",
    "RLinearGradient",
    "RMesh",
    "RNode",
    "RPaint",
    "RPath",
    "RPointCloud",
    "RPoints",
    "RSolidColor",
    "STROKE_WIDTH_UNIT",
    "RStroke",
    "placed_points",
    "size_scale",
]


# Paints: how an area or a line is colored.


#: Identifies a mobject within the process (:attr:`.Mobject.uid`); copies get new ones.
MobjectUid: TypeAlias = int


class RSolidColor(NamedTuple):
    """One color: the snapshot of a :class:`~.SolidColor` paint."""

    rgba: FloatRGBA


class RLinearGradient(NamedTuple):
    """Colors evenly spaced along the line from ``start`` to ``end``: the snapshot of
    a mobject's list of fill or stroke colors, its gradient.

    The points are in scene coordinates. Beyond its ends, the gradient keeps the
    color of the nearer end.
    """

    start: Point3D
    end: Point3D
    rgbas: FloatRGBA_Array


class RColorField(NamedTuple):
    """Colors in scene coordinates (a :class:`~.ColorField`), sampled where the
    path is drawn.

    ``grid``: ``(rows, columns, 4)`` straight-alpha sRGB floats, row 0 at the top;
    ``corners``: the upper left, upper right and lower left scene point of the
    grid's outer edges; ``opacity`` multiplies the alpha. The color at a point
    is :meth:`.ColorField.sample`'s. ``grid_id`` identifies the grid's storage
    only (equal ids, equal colors): one texture can serve many paints.
    """

    grid: npt.NDArray[np.float64]
    corners: Point3D_Array
    opacity: float
    grid_id: GridId


RPaint: TypeAlias = RSolidColor | RLinearGradient | RColorField


class RStroke(NamedTuple):
    """How a path's outline is drawn."""

    paint: RPaint
    #: Line width in the units of :attr:`.VMobject.stroke_width`.
    width: float
    joint: LineJointType
    cap: CapStyleType


# Payloads: what is drawn for one mobject.


class RPath(NamedTuple):
    """A vectorized path: the snapshot of a :class:`~.VMobject`.

    Slots of :attr:`RNode.versions`:

    - ``"geometry"``: ``points``, ``tolerance``
    - ``"fill"``: ``fill``, including the points a gradient's ends are taken from
    - ``"stroke"``, ``"background_stroke"``: ``stroke``, ``background_stroke``
      (paint as for the fill, width, joint and cap)
    - ``"material"``: ``material``
    - ``"depth_reference"``: ``depth_reference``
    """

    #: Cubic Bézier curves, ``POINTS_PER_CUBIC_CURVE`` points each; a new subpath
    #: starts where a curve does not start at the end of the one before.
    points: Point3D_Array
    fill: RPaint
    stroke: RStroke
    #: Drawn below the fill; ``None`` if it has no width.
    background_stroke: RStroke | None
    material: Material
    #: The point by which a camera with perspective orders paths by depth, or
    #: ``None`` if the path is drawn in scene order.
    depth_reference: Point3D | None
    #: Distance below which two points count as equal (closing subpaths).
    tolerance: float


class RPoints(NamedTuple):
    """A point cloud: the snapshot of a :class:`~.PMobject`.

    Slots: ``"geometry"`` (``points``), ``"colors"`` (``rgbas``, ``stroke_width``),
    and the node's ``"transform"``.

    ``points`` are where the cloud was made: :attr:`RNode.transform` places them.
    """

    points: Point3D_Array
    rgbas: FloatRGBA_Array
    stroke_width: float


class RPointLook(NamedTuple):
    """How the points of a :class:`RPointCloud` look (``PointCloud``'s style
    keywords). Renderers raise :class:`~.CapabilityError` for what they cannot draw.
    """

    #: ``"disc"`` (antialiased), ``"square"`` (whole pixels), ``"sphere"`` (lit
    #: impostor) or ``"gaussian"`` (a soft splat).
    shape: str = "disc"
    #: ``"scene"``: sizes are diameters in the cloud's own units, scaled with it by
    #: :func:`size_scale` of the node's transform; ``"pixels"``: in pixels at the
    #: frame's reference size (``RenderConfig.reference_pixel_size``), as
    #: ``stroke_width`` always was.
    size_units: str = "scene"
    #: The drawn diameter is kept within these, in pixels.
    min_pixels: float = 1.0
    max_pixels: float = 256.0
    #: ``"over"`` (alpha blending, in index order), ``"add"`` or ``"max"``.
    blend: str = "over"
    #: Additive counts in a float target, coloured by ``density_ramp``.
    density: bool = False
    #: RGBA stops from no density to the most (``density_scale`` maps counts
    #: onto them: ``"linear"``, ``"log"`` or ``"normalized"``).
    density_ramp: tuple[tuple[float, float, float, float], ...] = ()
    density_scale: str = "log"
    #: The density shown with the last stop (``"linear"``, ``"log"``).
    density_max: float = 100.0
    outline_width: float = 0.0
    outline_color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    glow: float = 0.0


class RPointCloud(NamedTuple):
    """A point cloud (:class:`~.PointCloud`): points drawn as discs, squares,
    spheres or splats, placed by :attr:`RNode.transform` and faded by
    :attr:`RNode.alpha`.

    Slots: ``"geometry"`` (``points``), ``"colors"`` (``colors``, ``color``),
    ``"sizes"`` (``sizes``, ``size``), ``"look"``, ``"range"`` (``start``,
    ``stop``), and the node's ``"transform"``.

    Arrays are shared between copies of a cloud (the same objects): a renderer
    may keep one upload per array.
    """

    #: ``(n, 3)``, where the cloud was made.
    points: Point3D_Array
    #: ``(n, 4)`` RGBA per point, or ``None``: every point is ``color``.
    colors: FloatRGBA_Array | None
    color: FloatRGBA
    #: ``(n,)`` diameters, or ``None``: every point is ``size``.
    sizes: np.ndarray | None
    size: float
    look: RPointLook
    #: The points shown, by index: ``points[start:stop]``.
    start: int
    stop: int


class RImage(NamedTuple):
    """A raster image, placed by its corner points: the snapshot of an
    :class:`~.AbstractImageMobject`.

    Slots: ``"geometry"`` (``points``), ``"pixels"`` (``pixel_array``,
    ``resampling_algorithm``).
    """

    pixel_array: RGBAPixelArray
    points: Point3D_Array
    resampling_algorithm: Resampling


class RCameraView(NamedTuple):
    """Where to show the view of another camera: the snapshot of an
    :class:`~.ImageMobjectFromCamera`.

    The renderer supplies the pixels: the picture of the :class:`.CameraView` with
    uid :attr:`view_uid` in the frame's ``camera_views``. Nodes of camera views have
    no key: the view can change without the mobject changing.
    """

    points: Point3D_Array
    resampling_algorithm: Resampling
    #: Which camera view's picture this node shows, by uid. A view shows its own;
    #: a copy shows that of the view of the same camera, as the
    #: :class:`.FrameBuilder` resolves copies.
    view_uid: MobjectUid


class RMesh(NamedTuple):
    """A triangle mesh (:class:`~.MeshMobject`).

    Slots: ``"geometry"`` (``points``, ``triangles``, ``faces``), ``"rgbas"``,
    ``"uvs"``, ``"texture"``, ``"material"``, ``"depth_test"``, ``"stroke"``
    (``stroke_rgbas``, ``stroke_width``), and the node's ``"transform"``.

    ``points`` are where the mesh was made: :attr:`RNode.transform` places them.
    """

    points: Point3D_Array
    #: Vertex indices, three per triangle.
    triangles: TriangleIndices_Array
    #: One color for the whole mesh, or one per vertex.
    rgbas: FloatRGBA_Array
    #: Texture coordinates per vertex; empty without a texture.
    uvs: UV_Array
    #: RGBA pixels; empty without a texture.
    texture: PixelArray
    material: Material
    #: Whether the mesh's fragments hide each other and what is behind them.
    depth_test: bool
    #: Polygons as vertex indices, in order around each (see
    #: :attr:`.MeshMobject.faces`); empty: the triangles.
    faces: Face_Array
    #: Outline colors of the faces: one, or one per face.
    stroke_rgbas: FloatRGBA_Array
    #: Outline width, in the units of :attr:`.VMobject.stroke_width`; 0 for none.
    stroke_width: float


Payload: TypeAlias = RPath | RPoints | RPointCloud | RImage | RCameraView | RMesh


# Placements: how a node is placed in the view.


class InScene(NamedTuple):
    """In the scene, drawn through the camera: how most nodes are placed."""


class FixedInFrame(NamedTuple):
    """Drawn as if the camera were at its default position and orientation (see
    :meth:`.Mobject.fix_in_frame`). Takes precedence over a fixed orientation.
    """


class FacingCamera(NamedTuple):
    """Moved with the projection of ``center``, but not rotated with the scene (see
    :meth:`.Mobject.fix_orientation`).
    """

    center: Point3D


Placement: TypeAlias = InScene | FixedInFrame | FacingCamera


class RNode(NamedTuple):
    """What a renderer draws for one mobject: the snapshot of a :class:`~.Mobject`."""

    #: Identifies the mobject within the process (see :attr:`.Mobject.uid`).
    uid: MobjectUid
    #: Equal keys: the same drawing from the same view; ``None``: draw anew. See the
    #: module documentation.
    key: Hashable | None
    #: A version per slot of the payload; see the module documentation.
    versions: Mapping[str, int]
    payload: Payload
    #: How the node is placed in the view. See the module documentation.
    placement: Placement

    #: Where a mesh or a point cloud is: a 4x4 affine matrix (last row ``0, 0, 0,
    #: 1``) that takes the payload's points to the scene, applied before fixing in
    #: frame or orientation; ``None`` for the identity and for every other payload.
    #: Its version is the ``"transform"`` slot.
    transform: np.ndarray | None = None
    #: Multiplies the opacity of everything the node draws, at drawing time (the
    #: payload's colours do not include it). Only point clouds set it so far; for
    #: every other payload it is 1.
    alpha: float = 1.0

    @property
    def is_fixed_in_frame(self) -> bool:
        """Whether the node is drawn as if the camera were at its default position."""
        return type(self.placement) is FixedInFrame


def size_scale(transform: np.ndarray | None) -> float:
    """The factor a node's :attr:`~RNode.transform` scales lengths by, for sizes
    given in the node's own units (a point cloud's ``"scene"`` sizes): the cube root
    of the absolute determinant of its linear part, which is the scale of a rotation
    and a uniform scaling; for a transform that flattens, the length of its longest
    axis. 1 for ``None``.
    """
    if transform is None:
        return 1.0
    linear = np.asarray(transform, dtype=np.float64)[:3, :3]
    volume = abs(float(np.linalg.det(linear)))
    if volume > 1e-12:
        return float(volume ** (1 / 3))
    return float(np.linalg.norm(linear, axis=0).max())


def placed_points(points: Point3D_Array, transform: np.ndarray | None) -> Point3D_Array:
    """``points`` placed by a node's :attr:`~RNode.transform`: ``points`` themselves
    for ``None``, else a new array.
    """
    if transform is None:
        return points
    matrix = np.asarray(transform, dtype=np.float64)
    placed: Point3D_Array = np.asarray(points, dtype=np.float64) @ matrix[:3, :3].T
    placed += matrix[:3, 3]
    return placed
