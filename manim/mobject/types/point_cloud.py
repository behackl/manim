"""Point clouds for GPU renderers: many points, each drawn as a disc, a square, a
lit sphere or a soft splat.

A :class:`PointCloud` keeps three things apart, as graphics engines do:

- its **data**: points where they were made, colours or values, sizes. These are
  read-only arrays, shared by copies, so a renderer can upload each once;
- its **look**: keywords such as ``shape``, ``size_units`` and ``blend`` (see
  :meth:`PointCloud.set_point_style`);
- its **placement and opacity**: a matrix (moving the cloud changes only the matrix)
  and one ``opacity`` number (fading changes only that number).

::

    cloud = PointCloud(points, color=PINK, size=0.03)
    cloud.shift(RIGHT)  # the matrix only
    cloud.set_opacity(0.5)  # one number
    cloud.set_point_style(shape="gaussian", blend="add")

The OpenGL and wgpu renderers draw every look; the Cairo renderer draws discs and
squares (slowly) and raises :class:`~.CapabilityError` for the rest.
"""

from __future__ import annotations

__all__ = ["PointCloud"]

import dataclasses
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np

from manim.appearance.paint import ValueColors
from manim.mobject._placement import (
    _IDENTITY,
    _MatrixPlaced,
    _PlacedPoints,
    _PlacementField,
)
from manim.mobject.mobject import Mobject
from manim.utils.color import WHITE, ManimColor, ParsableManimColor
from manim.utils.paths import straight_path
from manim.utils.versioned_fields import ArrayField, Field

if TYPE_CHECKING:
    from typing import Self

    from manim.mobject.types.vectorized_mobject import VMobject
    from manim.typing import PathFuncType, Point3DLike_Array

Shape = Literal["disc", "square", "sphere", "gaussian"]
SizeUnits = Literal["scene", "pixels"]
Blend = Literal["over", "add", "max"]
DensityScale = Literal["linear", "log", "normalized"]

#: The keywords of a point's look, and their defaults (see ``set_point_style``).
_LOOK_KEYWORDS = (
    "shape",
    "size_units",
    "min_pixels",
    "max_pixels",
    "blend",
    "density",
    "density_colors",
    "density_scale",
    "density_max",
    "outline_width",
    "outline_color",
    "glow",
)
_CHOICES: dict[str, tuple[str, ...]] = {
    "shape": get_args(Shape),
    "size_units": get_args(SizeUnits),
    "blend": get_args(Blend),
    "density_scale": get_args(DensityScale),
}
#: Settings that cannot be blended: they switch at the end of an animation.
_DISCRETE = ("shape", "size_units", "blend", "density", "density_scale")

_DEFAULT_DENSITY_COLORS = ("#120A24", "#6C43C2", "#F143A2", "#FF9347", "#FFF4D6")


def _rgba(color: ParsableManimColor | None, opacity: float = 1.0) -> np.ndarray:
    return np.array(
        ManimColor(color if color is not None else WHITE).to_rgba_with_alpha(opacity)
    )


@dataclasses.dataclass(frozen=True)
class _PointStyle:
    """How the points of a cloud look: the values of ``PointCloud``'s style
    keywords, in one immutable value (one field, one cache key).
    """

    shape: str = "disc"
    size_units: str = "scene"
    min_pixels: float = 1.0
    max_pixels: float = 256.0
    blend: str = "over"
    density: bool = False
    density_colors: tuple[tuple[float, float, float, float], ...] = ()
    density_scale: str = "log"
    density_max: float = 100.0
    outline_width: float = 0.0
    outline_color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    glow: float = 0.0

    def changed(self, **changes: Any) -> _PointStyle:
        """This look with ``changes`` (keyword values as users give them)."""
        values: dict[str, Any] = {}
        for name, value in changes.items():
            if name not in _LOOK_KEYWORDS:
                raise TypeError(f"Unknown point style keyword {name!r}.")
            if value is None and name != "outline_color":
                continue
            if name in _CHOICES and value not in _CHOICES[name]:
                choices = ", ".join(repr(c) for c in _CHOICES[name])
                raise ValueError(f"{name} must be one of {choices}; got {value!r}.")
            if name == "density_colors":
                value = tuple(tuple(_rgba(c)) for c in value)
                if len(value) < 2:
                    raise ValueError("density_colors needs two or more colors.")
            elif name == "outline_color":
                value = tuple(_rgba(value if value is not None else "#000000"))
            elif name == "density":
                value = bool(value)
            elif name in ("shape", "size_units", "blend", "density_scale"):
                value = str(value)
            else:
                value = float(value)
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"{name} must be a number >= 0; got {value!r}.")
            values[name] = value
        style = dataclasses.replace(self, **values)
        if style.density and not style.density_colors:
            style = dataclasses.replace(
                style,
                density_colors=tuple(tuple(_rgba(c)) for c in _DEFAULT_DENSITY_COLORS),
            )
        if style.min_pixels > style.max_pixels:
            raise ValueError("min_pixels must not be larger than max_pixels.")
        return style

    def interpolate(self, other: _PointStyle, alpha: float) -> _PointStyle:
        """Between two looks: numbers and colours blend, choices switch at the end."""
        if alpha <= 0 or self == other:
            return self
        if alpha >= 1:
            return other
        values: dict[str, Any] = {}
        for field in dataclasses.fields(self):
            a, b = getattr(self, field.name), getattr(other, field.name)
            if field.name in _DISCRETE or field.name == "density_colors" or a == b:
                values[field.name] = a
            elif isinstance(a, tuple):
                values[field.name] = tuple(
                    float(x) for x in (1 - alpha) * np.array(a) + alpha * np.array(b)
                )
            else:
                values[field.name] = (1 - alpha) * a + alpha * b
        return _PointStyle(**values)


_DEFAULT_STYLE = _PointStyle()


def _inside(polygon: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether each of ``points`` (``(m, 2)``) is inside ``polygon`` (``(k, 2)``,
    closed or not), by the even-odd rule.
    """
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    a, b = polygon, np.roll(polygon, -1, axis=0)
    ax, ay, bx, by = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    crosses = (ay > y) != (by > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = ax + (y - ay) * (bx - ax) / (by - ay)
    inside: np.ndarray = (crosses & (x < at)).sum(axis=1) % 2 == 1
    return inside


class PointCloud(_MatrixPlaced):
    """Many points, drawn as discs, squares, lit spheres or soft splats.

    Parameters
    ----------
    points
        The points, shape ``(n, 3)`` (or ``(n, 2)``: ``z`` is 0).
    color
        One colour for every point, or one per point (``(n, 3)`` or ``(n, 4)`` RGB(A)
        values in ``[0, 1]``, or a list of colours).
    values, value_colors
        Instead of ``color``: one number per point, coloured by ``value_colors``
        (a :class:`~.ValueColors`; by default blue to white to red over the values'
        range).
    size
        The diameter of every point, or one per point, in ``size_units``.
    opacity
        Multiplies the opacity of every point. Changing it (``set_opacity``, fades)
        changes this one number only.
    shape
        ``"disc"`` (antialiased, the default), ``"square"`` (whole pixels, as
        ``PMobject`` draws), ``"sphere"`` (shaded as a ball) or ``"gaussian"`` (a
        soft splat).
    size_units
        ``"scene"`` (the default): diameters in scene units, part of the cloud's
        geometry: they scale with the cloud (``cloud.scale(2)`` doubles them), get
        smaller further away and larger when the camera zooms in; ``"pixels"``:
        diameters in pixels at the reference frame size (``stroke_width`` of
        ``PMobject``), whatever the cloud's scale.
    min_pixels, max_pixels
        Points are drawn no smaller and no larger than these, in pixels.
    blend
        ``"over"`` (the default; points cover what is behind, in index order),
        ``"add"`` (colours add up: overlapping points glow) or ``"max"``.
    density
        Count overlapping points instead and colour the count by
        ``density_colors`` (from none to ``density_max`` points), with
        ``density_scale`` ``"log"`` (the default), ``"linear"`` or ``"normalized"``
        (by the frame's largest count). Shows the structure of very dense clouds.
    outline_width, outline_color
        A ring around each disc, its width a fraction of the diameter.
    glow
        A soft halo around each point, as a fraction of its diameter.
    """

    _local = "local_points"
    # The colours mapped from values are kept until values or mapping change.
    _shared_on_copy = frozenset({"_placed", "_support", "_mapped"})
    _hash_excluded_attributes = frozenset({"_placed", "_support", "_mapped"})
    local_points: ArrayField[np.ndarray] = _PlacementField(np.float64)
    points = _PlacedPoints("local_points")
    #: ``(n, 4)`` colours, or empty: every point is :attr:`base_color`.
    colors: ArrayField[np.ndarray] = ArrayField(np.float64)
    base_color: ArrayField[np.ndarray] = ArrayField(np.float64)
    #: ``(n,)`` values coloured by :attr:`value_colors`, or empty.
    values: ArrayField[np.ndarray] = ArrayField(np.float64)
    value_colors: Field[ValueColors | None] = Field()
    #: ``(n,)`` diameters, or empty: every point is :attr:`base_size`.
    sizes: ArrayField[np.ndarray] = ArrayField(np.float64)
    base_size: Field[float] = Field()
    opacity: Field[float] = Field()
    point_style: Field[_PointStyle] = Field()
    #: The points shown, by index: ``[shown_first, shown_first + shown_count)``.
    shown_first: Field[int] = Field()
    shown_count: Field[int] = Field()

    def __init__(
        self,
        points: Point3DLike_Array | None = None,
        color: ParsableManimColor | Sequence[ParsableManimColor] | np.ndarray = WHITE,
        values: Sequence[float] | np.ndarray | None = None,
        value_colors: ValueColors | None = None,
        size: float | Sequence[float] | np.ndarray = 0.03,
        opacity: float = 1.0,
        *,
        shape: Shape = "disc",
        size_units: SizeUnits = "scene",
        min_pixels: float = 1.0,
        max_pixels: float = 256.0,
        blend: Blend = "over",
        density: bool = False,
        density_colors: Sequence[ParsableManimColor] | None = None,
        density_scale: DensityScale = "log",
        density_max: float = 100.0,
        outline_width: float = 0.0,
        outline_color: ParsableManimColor | None = None,
        glow: float = 0.0,
        **kwargs: Any,
    ) -> None:
        self.local_points = np.zeros((0, 3))
        self.matrix = _IDENTITY
        self.colors = np.zeros((0, 4))
        self.base_color = _rgba(WHITE)
        self.values = np.zeros(0)
        self.value_colors = None
        self.sizes = np.zeros(0)
        self.base_size = 0.03
        self.opacity = float(opacity)
        self.point_style = _DEFAULT_STYLE.changed(
            shape=shape,
            size_units=size_units,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
            blend=blend,
            density=density,
            density_colors=density_colors,
            density_scale=density_scale,
            density_max=density_max,
            outline_width=outline_width,
            outline_color=outline_color,
            glow=glow,
        )
        self.shown_first = 0
        self.shown_count = -1
        super().__init__(**kwargs)
        if points is not None:
            self.set_points(points)
        if values is not None:
            self.set_values(values, value_colors)
        else:
            self.set_color(color)
        self.set_size(size)

    # Data

    def set_points(self, points: Point3DLike_Array) -> Self:
        """Replace the points (and reset the placement). Per-point colours, values
        and sizes must still match their number.
        """
        array = np.asarray(points, dtype=float)
        if array.ndim != 2 or array.shape[1] not in (2, 3):
            raise ValueError(
                f"points must have shape (n, 2) or (n, 3); got {array.shape}."
            )
        if array.shape[1] == 2:
            array = np.column_stack([array, np.zeros(len(array))])
        self.points = array
        self.shown_first, self.shown_count = 0, -1
        return self

    def _check_length(self, name: str, array: np.ndarray) -> None:
        if len(array) != len(self.local_points):
            raise ValueError(
                f"{name} has {len(array)} rows for {len(self.local_points)} points."
            )

    def set_color(  # type: ignore[override]
        self,
        color: ParsableManimColor | Sequence[ParsableManimColor] | np.ndarray = WHITE,
        family: bool = True,
    ) -> Self:
        """One colour for every point, or one per point (``(n, 3)``/``(n, 4)``
        values, or a list of colours as long as the points).
        """
        if isinstance(color, np.ndarray) and color.ndim == 2:
            rgba = np.asarray(color, dtype=float)
            if rgba.shape[1] == 3:
                rgba = np.column_stack([rgba, np.ones(len(rgba))])
            self._check_length("color", rgba)
            self.colors = rgba
        elif (
            not isinstance(color, (str, ManimColor, np.ndarray))
            and isinstance(color, Sequence)
            and len(color) == len(self.local_points)
            and len(color) > 4
        ):
            rgba = np.array([ManimColor(c).to_rgba() for c in color])
            self.colors = rgba
        else:
            self.base_color = _rgba(color)
            self.colors = np.zeros((0, 4))
            self.color = ManimColor(color)
        self.values, self.value_colors = np.zeros(0), None
        if family:
            for mob in self.submobjects:
                mob.set_color(color, family=True)
        return self

    def set_values(
        self,
        values: Sequence[float] | np.ndarray,
        value_colors: ValueColors | None = None,
    ) -> Self:
        """Colour each point by a number: ``value_colors`` (by default blue, white
        and red over the values' range) turns numbers into colours.
        """
        array = np.asarray(values, dtype=float).reshape(-1)
        self._check_length("values", array)
        if value_colors is None:
            low, high = (
                (float(array.min()), float(array.max())) if len(array) else (0, 1)
            )
            value_colors = ValueColors(
                ["#335DCE", WHITE, "#F143A2"], (low, high if high > low else low + 1)
            )
        self.values, self.value_colors = array, value_colors
        self.colors = np.zeros((0, 4))
        # Mapped now, so copies made from here on share the mapped colours.
        self._drawn_colors()
        return self

    def set_size(self, size: float | Sequence[float] | np.ndarray) -> Self:
        """The diameter of every point, or one per point (in ``size_units``)."""
        array = np.asarray(size, dtype=float)
        if array.ndim == 0:
            self.base_size = float(array)
            self.sizes = np.zeros(0)
        else:
            self._check_length("size", array.reshape(-1))
            self.sizes = array.reshape(-1)
        return self

    def set_opacity(self, opacity: float, family: bool = True) -> Self:
        """Multiply the opacity of every point by ``opacity`` (changes no point)."""
        self.opacity = float(opacity)
        if family:
            for mob in self.submobjects:
                if hasattr(mob, "set_opacity"):
                    mob.set_opacity(opacity, family=True)
        return self

    def fade(self, darkness: float = 0.5, family: bool = True) -> Self:
        self.opacity = self.opacity * (1 - darkness)
        return super().fade(darkness, family)

    def set_point_style(self, **style: Any) -> Self:
        """Change how the points look; only the keywords given change. The keywords
        are those of :class:`PointCloud`: ``shape``, ``size_units``, ``min_pixels``,
        ``max_pixels``, ``blend``, ``density``, ``density_colors``,
        ``density_scale``, ``density_max``, ``outline_width``, ``outline_color``,
        ``glow``.
        """
        self.point_style = self.point_style.changed(**style)
        return self

    def match_style(self, other: PointCloud) -> Self:
        """Look like ``other`` (its style keywords; not its colours or sizes)."""
        self.point_style = other.point_style
        return self

    def get_point_style(self) -> dict[str, Any]:
        """The style keywords and their current values."""
        return dataclasses.asdict(self.point_style)

    def point_colors(self) -> np.ndarray:
        """The colour of every point, ``(n, 4)``, before ``opacity``."""
        colors = self._drawn_colors()
        if colors is not None:
            return colors
        return np.repeat(self.base_color[None], len(self.local_points), axis=0)

    def _drawn_colors(self) -> np.ndarray | None:
        """The per-point colours renderers get (read-only, kept while values and
        mapping stay), or ``None`` when every point is :attr:`base_color`.
        """
        if len(self.colors):
            return self.colors
        values, mapping = self.values, self.value_colors
        if not len(values) or mapping is None:
            return None
        kept = self.__dict__.get("_mapped")
        if kept is not None and kept[0] is values and kept[1] is mapping:
            return kept[2]
        colors = np.asarray(mapping(values))
        colors.flags.writeable = False
        self.__dict__["_mapped"] = (values, mapping, colors)
        return colors

    # Constructors

    @classmethod
    def from_function(
        cls,
        function: Callable[[np.ndarray], np.ndarray],
        count: int,
        seed: int = 0,
        **kwargs: Any,
    ) -> Self:
        """``count`` points ``function(u)`` for ``u`` uniform in ``[0, 1)``, shape
        ``(count,)``; ``function`` returns ``(count, 3)`` points.
        """
        u = np.random.default_rng(seed).random(count)
        return cls(np.asarray(function(u), dtype=float), **kwargs)

    @classmethod
    def on_curve(cls, vmobject: VMobject, count: int, **kwargs: Any) -> Self:
        """``count`` points spread evenly along a path (by its parameter)."""
        points = np.array(
            [vmobject.point_from_proportion(t) for t in np.linspace(0, 1, count)]
        )
        return cls(points, **kwargs)

    @classmethod
    def in_shape(
        cls, vmobject: VMobject, count: int, seed: int = 0, **kwargs: Any
    ) -> Self:
        """``count`` points uniformly random inside a closed path (in its plane,
        the ``xy`` plane), by rejection sampling.
        """
        outline = np.array(
            [vmobject.point_from_proportion(t)[:2] for t in np.linspace(0, 1, 400)]
        )
        low, high = outline.min(axis=0), outline.max(axis=0)
        rng = np.random.default_rng(seed)
        found: list[np.ndarray] = []
        total = 0
        while total < count:
            candidates = rng.uniform(low, high, (max(64, 2 * (count - total)), 2))
            inside = candidates[_inside(outline, candidates)]
            found.append(inside)
            total += len(inside)
        xy = np.concatenate(found)[:count]
        z = np.full(
            count,
            float(np.mean(vmobject.points[:, 2])) if len(vmobject.points) else 0.0,
        )
        return cls(np.column_stack([xy, z]), **kwargs)

    @classmethod
    def grid(
        cls,
        x_range: tuple[float, float, float] = (-4.0, 4.0, 0.25),
        y_range: tuple[float, float, float] = (-4.0, 4.0, 0.25),
        **kwargs: Any,
    ) -> Self:
        """Points on a grid, ``(start, stop, step)`` along x and y (stop included)."""
        xs = np.arange(x_range[0], x_range[1] + x_range[2] / 2, x_range[2])
        ys = np.arange(y_range[0], y_range[1] + y_range[2] / 2, y_range[2])
        x, y = np.meshgrid(xs, ys)
        return cls(np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)]), **kwargs)

    def resampled(self, count: int, seed: int = 0) -> Self:
        """A copy with ``count`` points (drawn from these, with repetition when there
        are fewer), so that it can be transformed into a cloud of ``count`` points.
        """
        n = len(self.local_points)
        if n == 0:
            raise ValueError("A cloud without points cannot be resampled.")
        rng = np.random.default_rng(seed)
        index = (
            np.sort(rng.choice(n, count, replace=False))
            if count <= n
            else np.sort(np.concatenate([np.arange(n), rng.choice(n, count - n)]))
        )
        result = self.copy()
        result.local_points = self.local_points[index]
        for name in ("colors", "values", "sizes"):
            array = getattr(self, name)
            if len(array):
                setattr(result, name, array[index])
        result.shown_first, result.shown_count = 0, -1
        return result

    # Animation

    def get_num_points(self) -> int:
        return len(self.local_points)

    def shown_range(self) -> tuple[int, int]:
        """The first point shown and how many (``-1`` count: to the end)."""
        n = len(self.local_points)
        count = n - self.shown_first if self.shown_count < 0 else self.shown_count
        first = min(max(self.shown_first, 0), n)
        return first, max(0, min(count, n - first))

    def align_points(self, mobject: Mobject) -> Self:
        if isinstance(mobject, PointCloud) and len(mobject.local_points) != len(
            self.local_points
        ):
            raise ValueError(
                f"Transforming a cloud of {len(self.local_points)} points into one of "
                f"{len(mobject.local_points)}: use cloud.resampled("
                f"{len(mobject.local_points)}) to give them as many points."
            )
        if not isinstance(mobject, PointCloud):
            raise TypeError(
                f"A PointCloud can only be transformed into a PointCloud, not "
                f"{type(mobject).__name__}."
            )
        return self

    def interpolate(
        self,
        mobject1: Mobject,
        mobject2: Mobject,
        alpha: float,
        path_func: PathFuncType = straight_path(),
    ) -> Self:
        if not self._interpolate_placement(mobject1, mobject2, alpha, path_func):
            assert isinstance(mobject1, PointCloud)
            assert isinstance(mobject2, PointCloud)
            if (
                mobject1.local_points is mobject2.local_points
                and mobject1.matrix is mobject2.matrix
            ):
                self.local_points, self.matrix = mobject1.local_points, mobject1.matrix
            else:
                self.points = path_func(mobject1.points, mobject2.points, alpha)
        self.interpolate_color(mobject1, mobject2, alpha)
        return self

    def interpolate_color(
        self, mobject1: Mobject, mobject2: Mobject, alpha: float
    ) -> Self:
        assert isinstance(mobject1, PointCloud)
        assert isinstance(mobject2, PointCloud)

        def mix(a: Any, b: Any) -> Any:
            # Equal values stay the value they are (no new version every frame).
            if a is b:
                return a
            if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
                if a.shape == b.shape and np.array_equal(a, b):
                    return a
                if a.shape != b.shape:
                    return a if alpha < 1 else b
                return (1 - alpha) * a + alpha * b
            if a == b:
                return a
            return (1 - alpha) * a + alpha * b

        one, two = mobject1, mobject2
        if len(one.colors) or len(two.colors):
            self.colors = mix(one.point_colors(), two.point_colors())
            self.values, self.value_colors = one.values[:0], None
        else:
            # The empty arrays of ``one`` (assigning a new one is a new version).
            self.colors = one.colors
            self.base_color = mix(one.base_color, two.base_color)
            if one.value_colors is not None and two.value_colors is not None:
                self.values = mix(one.values, two.values)
                self.value_colors = (
                    one.value_colors
                    if one.value_colors is two.value_colors
                    else one.value_colors.interpolate(two.value_colors, alpha)
                )
            else:
                self.values = one.values if alpha < 1 else two.values
                self.value_colors = one.value_colors if alpha < 1 else two.value_colors
        if len(one.sizes) or len(two.sizes):
            sizes = [
                m.sizes if len(m.sizes) else np.full(len(m.local_points), m.base_size)
                for m in (one, two)
            ]
            self.sizes = mix(*sizes)
        else:
            self.sizes = one.sizes
            self.base_size = float(mix(one.base_size, two.base_size))
        self.opacity = float(mix(one.opacity, two.opacity))
        self.point_style = one.point_style.interpolate(two.point_style, alpha)
        return self

    def pointwise_become_partial(self, mobject: Mobject, a: float, b: float) -> Self:
        """Show the points of ``mobject`` from proportion ``a`` to ``b`` by index
        (nothing is sliced: only which points are shown changes).
        """
        assert isinstance(mobject, PointCloud)
        self._take_points(mobject)
        n = len(mobject.local_points)
        low, high = int(np.floor(a * n)), int(np.ceil(b * n))
        self.shown_first, self.shown_count = low, max(0, high - low)
        return self

    def get_point_mobject(self, center: Any = None) -> PointCloud:  # type: ignore[override]
        point = PointCloud(
            np.zeros((1, 3)) if center is None else np.asarray(center).reshape(1, 3)
        )
        point.match_style(self)
        return point

    def point_from_proportion(self, alpha: float) -> np.ndarray:
        """The point at proportion ``alpha`` of the points, by index."""
        n = len(self.local_points)
        if n == 0:
            raise ValueError("A cloud without points has no point at a proportion.")
        return np.asarray(self.points[min(int(alpha * (n - 1) + 0.5), n - 1)])
