"""PointCloud: data shared and placed by a matrix, the look set by keywords, opacity
one number; drawn alike by Cairo and OpenGL for discs and squares.
"""

from __future__ import annotations

from contextlib import closing

import numpy as np
import pytest

from manim import (
    BLUE,
    PINK,
    RED,
    RIGHT,
    UP,
    WHITE,
    Camera,
    Circle,
    Create,
    FadeIn,
    PointCloud,
    ShowPassingFlash,
    Transform,
    ValueColors,
)
from manim.renderer.extract import snapshot
from manim.renderer.frame import FrameBuilder
from manim.renderer.protocol import CapabilityError
from manim.utils.versioned_fields import field_version

W, H = 160, 90


def _points(n=200, seed=0):
    return np.random.default_rng(seed).normal(0, 1, (n, 3)) * [1.5, 1, 0]


def _renderer(name):
    if name == "cairo":
        from manim.renderer.cairo import CairoRenderer

        return CairoRenderer()
    from manim.renderer.opengl.renderer import OpenGLRenderer

    return OpenGLRenderer()


def _draw(name, mobjects, size=(W, H), reference=None):
    import dataclasses

    with closing(_renderer(name)) as renderer:
        nodes, config = FrameBuilder(*size).build(Camera(), mobjects)
        if reference is not None:
            config = dataclasses.replace(config, reference_pixel_size=reference)
        return renderer.render(nodes, config).pixels().astype(int)


RENDERERS = pytest.mark.parametrize("renderer", ["cairo", "opengl"])

# -- the mobject ---------------------------------------------------------------


def test_the_look_is_set_by_keywords_and_checked():
    cloud = PointCloud(_points(), shape="square", size_units="pixels", size=3)
    assert cloud.get_point_style()["shape"] == "square"
    cloud.set_point_style(blend="add", glow=0.5)
    style = cloud.get_point_style()
    assert (style["shape"], style["blend"], style["glow"]) == ("square", "add", 0.5)
    with pytest.raises(ValueError, match="'disc', 'square'"):
        cloud.set_point_style(shape="blob")
    with pytest.raises(TypeError, match="Unknown"):
        cloud.set_point_style(shaep="disc")
    other = PointCloud(_points(), shape="gaussian")
    cloud.match_style(other)
    assert cloud.get_point_style()["shape"] == "gaussian"


def test_opacity_is_one_number_and_changes_no_point_data():
    cloud = PointCloud(_points(), color=PINK)
    data = {name: field_version(cloud, name) for name in ("local_points", "colors")}
    cloud.set_opacity(0.3)
    assert cloud.opacity == 0.3
    assert {n: field_version(cloud, n) for n in data} == data
    node = snapshot(cloud)
    assert node.alpha == 0.3
    cloud.fade(0.5)
    assert cloud.opacity == pytest.approx(0.15)


def test_fade_in_animates_the_opacity_only():
    cloud = PointCloud(_points(), color=PINK, opacity=0.8)
    animation = FadeIn(cloud)
    animation.begin()
    colors = field_version(cloud, "colors"), field_version(cloud, "base_color")
    for alpha, expected in ((0.0, 0.0), (0.5, 0.4), (1.0, 0.8)):
        animation.interpolate(alpha)
        assert cloud.opacity == pytest.approx(expected)
    assert (
        field_version(cloud, "colors"),
        field_version(cloud, "base_color"),
    ) == colors


def test_values_are_coloured_by_value_colors():
    mapping = ValueColors([BLUE, RED], domain=(0, 1))
    cloud = PointCloud(np.zeros((3, 3)), values=[0, 0.5, 2], value_colors=mapping)
    colors = cloud.point_colors()
    np.testing.assert_allclose(colors[0], mapping([0])[0])
    np.testing.assert_allclose(colors[2], mapping([1])[0])  # clamped
    np.testing.assert_allclose(colors[1], (mapping([0])[0] + mapping([1])[0]) / 2)
    # Mapped once while values and mapping stay.
    assert snapshot(cloud).payload.colors is snapshot(cloud).payload.colors


def test_value_colors_interpolate_stops_and_domain():
    a = ValueColors([BLUE, RED], domain=(0, 1))
    b = ValueColors([WHITE, WHITE, PINK], domain=(2, 4))
    half = a.interpolate(b, 0.5)
    assert half.domain == (1.0, 2.5)
    assert len(half.rgbas) == 3
    with pytest.raises(ValueError):
        ValueColors([RED], (0, 1))
    with pytest.raises(ValueError):
        ValueColors([RED, BLUE], (1, 1))


def test_transforms_need_equal_counts_and_point_to_resampled():
    big, small = PointCloud(_points(200)), PointCloud(_points(50))
    with pytest.raises(ValueError, match=r"resampled\(50\)"):
        Transform(big, small).begin()
    assert len(big.local_points) == 200  # nothing stretched
    animation = Transform(big.resampled(50), small)
    animation.begin()
    animation.interpolate(1.0)
    np.testing.assert_allclose(animation.mobject.points, small.points)


def test_moves_and_equal_colours_keep_the_data_versions():
    cloud = PointCloud(_points(), color=PINK)
    animation = Transform(cloud, cloud.copy().shift(RIGHT).rotate(0.4))
    animation.begin()
    animation.interpolate(0.2)
    versions = {
        name: field_version(cloud, name)
        for name in ("local_points", "colors", "base_color", "sizes", "point_style")
    }
    for alpha in (0.5, 0.9):
        animation.interpolate(alpha)
    assert {n: field_version(cloud, n) for n in versions} == versions


@pytest.mark.parametrize(
    ("make", "expected"),
    [
        (lambda c: Create(c), [(0, 0), (0, 100), (0, 200)]),
        (lambda c: ShowPassingFlash(c, time_width=0.5), None),
    ],
    ids=["Create", "ShowPassingFlash"],
)
def test_partial_displays_change_the_shown_range_only(make, expected):
    cloud = PointCloud(_points(200))
    points = cloud.local_points
    animation = make(cloud)
    animation.begin()
    ranges = []
    for alpha in (0.0, 0.5, 1.0):
        animation.interpolate(alpha)
        assert cloud.local_points is points
        ranges.append(cloud.shown_range())
    if expected is not None:
        assert ranges == expected
    else:
        # The window moves: both ends change, the lower one beyond 0.
        assert ranges[1][0] > 0
        assert ranges[1][1] > 0


def test_constructors():
    assert len(PointCloud.grid((-1, 1, 0.5), (-1, 1, 1)).local_points) == 15
    inside = PointCloud.in_shape(Circle(radius=2), 300)
    assert len(inside.local_points) == 300
    assert (np.linalg.norm(inside.points[:, :2], axis=1) <= 2 + 1e-6).all()
    curve = PointCloud.on_curve(Circle(), 10)
    # Circle is cubic Bezier curves: on the circle to within 1e-3.
    np.testing.assert_allclose(np.linalg.norm(curve.points, axis=1), 1, atol=1e-3)
    fn = PointCloud.from_function(lambda u: np.column_stack([u, u, u]), 20)
    assert fn.points.shape == (20, 3)


def test_copies_share_their_arrays():
    cloud = PointCloud(_points(), values=np.arange(200.0))
    twin = cloud.copy().shift(UP)
    assert twin.local_points is cloud.local_points
    assert snapshot(twin).payload.colors is snapshot(cloud).payload.colors


def test_point_from_proportion():
    cloud = PointCloud(np.column_stack([np.arange(5.0), np.zeros(5), np.zeros(5)]))
    np.testing.assert_allclose(cloud.point_from_proportion(0.5), [2, 0, 0])


# -- drawing -------------------------------------------------------------------


@RENDERERS
@pytest.mark.parametrize(
    "look",
    [
        {"shape": "disc", "size": 0.25},
        {"shape": "square", "size": 5, "size_units": "pixels"},
        {"shape": "disc", "size": 0.3, "outline_width": 0.15, "outline_color": WHITE},
    ],
    ids=["disc", "square", "outline"],
)
def test_discs_and_squares_are_drawn_alike_on_cairo_and_opengl(renderer, look):
    cloud = PointCloud(_points(60), color=PINK, **look).shift(0.3 * RIGHT)
    cairo, opengl = _draw("cairo", [cloud]), _draw("opengl", [cloud])
    assert (opengl[..., :3].max(-1) > 30).mean() > 0.02
    # Antialiased edges differ a little.
    assert (np.abs(cairo - opengl).max(-1) > 48).mean() < 0.03


@RENDERERS
def test_opacity_multiplies_the_colour_alpha_at_drawing(renderer):
    # A point of colour alpha 0.5 in a cloud of opacity 0.5: alpha 0.25 over black.
    def centre(opacity):
        cloud = PointCloud(
            np.zeros((1, 3)),
            color=np.array([[1.0, 1.0, 1.0, 0.5]]),
            size=1.0,
            opacity=opacity,
        )
        return _draw(renderer, [cloud])[H // 2, W // 2, 0]

    assert centre(1.0) == pytest.approx(0.5 * 255, abs=3)
    assert centre(0.5) == pytest.approx(0.25 * 255, abs=3)
    assert centre(0.0) == 0


@RENDERERS
def test_pixel_sizes_are_meant_at_the_reference_size(renderer):
    # stroke_width semantics: 1 + (size - 1) * target / reference pixels.
    cloud = PointCloud(np.zeros((1, 3)), shape="square", size_units="pixels", size=9)

    def width(size):
        lit = _draw(renderer, [cloud], size, reference=(1920, 1080))[..., 0] > 128
        return int(lit.any(axis=0).sum())

    big, small = width((1920, 1080)), width((480, 270))
    assert big == 9
    assert small == 3  # 1 + 8 * 0.25


@RENDERERS
def test_a_partial_range_draws_only_those_points(renderer):
    points = np.column_stack([np.linspace(-6, 6, 13), np.zeros(13), np.zeros(13)])
    cloud = PointCloud(points, shape="square", size_units="pixels", size=4)
    cloud.shown_first, cloud.shown_count = 3, 4
    lit = _draw(renderer, [cloud])[..., 0] > 128
    columns = np.flatnonzero(lit.any(axis=0))
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    assert len(groups) == 4
    # The fourth to seventh point: x = -3 .. 0.
    centres = [g.mean() for g in groups]
    np.testing.assert_allclose(
        centres, [W / 2 + x * W / 14.222 for x in (-3, -2, -1, 0)], atol=2
    )


def test_spheres_hide_the_spheres_behind_them_on_opengl():
    # Drawn first, in front: still shown where the second, behind, overlaps it.
    points = np.array([[0.0, 0, 1], [0.05, 0, -1]])
    colors = np.array([[1.0, 0, 0, 1], [0, 0, 1.0, 1]])
    for shape, front_shows in (("sphere", True), ("disc", False)):
        cloud = PointCloud(points, color=colors, size=0.6, shape=shape)
        centre = _draw("opengl", [cloud])[H // 2, W // 2, :3]
        assert (centre[0] > centre[2]) == front_shows, shape


def test_cairo_raises_for_what_it_cannot_draw():
    for look in (
        {"shape": "sphere"},
        {"shape": "gaussian"},
        {"blend": "add"},
        {"density": True},
    ):
        with pytest.raises(CapabilityError):
            _draw("cairo", [PointCloud(_points(5), **look)])


def test_opengl_uploads_shared_arrays_once():
    from manim.renderer.opengl.renderer import OpenGLRenderer

    cloud = PointCloud(_points(500), values=np.arange(500.0))
    copies = [cloud.copy().shift(0.1 * i * RIGHT) for i in range(5)]
    builder = FrameBuilder(W, H)
    with closing(OpenGLRenderer()) as renderer:
        renderer.render(*builder.build(Camera(), copies))
        clouds = renderer._snapshot_drawing._clouds
        first = clouds.uploaded
        for copy in copies:
            copy.shift(UP).set_opacity(0.5)
        renderer.render(*builder.build(Camera(), copies))
        # Positions and colours once each (and the shared constant size).
        assert first == 3
        assert clouds.uploaded == first


@pytest.mark.parametrize("renderer", ["opengl"])
def test_density_counts_stay_exact_up_to_many_overlaps(renderer):
    # Coincident points, linear scale up to 10^5: 1, 10^2, 10^4 and 10^5 points are
    # told apart, and 10^5 reaches the last colour, 5 * 10^4 the middle one (a half
    # float target would stop changing at 2048, or clamp at 65504).
    from manim.mobject.types.point_cloud import _DEFAULT_DENSITY_COLORS
    from manim.utils.color import ManimColor

    def centre(count):
        cloud = PointCloud(
            np.zeros((count, 3)),
            size=0.6,  # the centre pixel fully covered by every point
            density=True,
            density_scale="linear",
            density_max=1e5,
        )
        return _draw(renderer, [cloud])[H // 2, W // 2, :3]

    values = [tuple(centre(n)) for n in (1, 100, 10_000, 100_000)]
    assert len(set(values)) == 4
    last = np.array(ManimColor(_DEFAULT_DENSITY_COLORS[-1]).to_rgb()) * 255
    middle = np.array(ManimColor(_DEFAULT_DENSITY_COLORS[2]).to_rgb()) * 255
    np.testing.assert_allclose(values[-1], last, atol=3)
    np.testing.assert_allclose(centre(50_000), middle, atol=3)


@pytest.mark.parametrize("renderer", ["opengl"])
def test_density_opacity_applies_after_normalising(renderer):
    points = _points(3000)

    def frame(opacity, count=3000):
        cloud = PointCloud(
            points[:count],
            size=0.05,
            density=True,
            density_scale="normalized",
            opacity=opacity,
        )
        return _draw(renderer, [cloud])

    full, half, none = frame(1.0), frame(0.5), frame(0.0)
    assert full.max() > 100
    np.testing.assert_allclose(half[..., :3].max(), full[..., :3].max() / 2, atol=4)
    assert none[..., :3].max() == 0
    # Nothing drawn: an empty accumulation target resolves to nothing.
    empty = PointCloud(points[:10], size=0.05, density=True, density_scale="normalized")
    empty.shown_count = 0
    assert _draw(renderer, [empty])[..., :3].max() == 0


@RENDERERS
def test_scene_sizes_scale_with_the_cloud_and_pixel_sizes_do_not(renderer):
    def width(cloud):
        lit = _draw(renderer, [cloud])[..., 0] > 128
        return int(lit.any(axis=0).sum())

    disc = PointCloud(np.zeros((1, 3)), shape="square", size=0.5)
    pixels = PointCloud(np.zeros((1, 3)), shape="square", size=6, size_units="pixels")
    one = width(disc)
    assert width(disc.copy().scale(2)) == pytest.approx(2 * one, abs=1)
    # A stretch scales by the cube root of the volume: 8 along x is 2.
    assert width(disc.copy().stretch(8, 0)) == pytest.approx(2 * one, abs=1)
    assert width(pixels.copy().scale(3)) == width(pixels)


def test_size_scale():
    from manim.renderer.snapshot import size_scale

    assert size_scale(None) == 1
    rotated = np.identity(4)
    rotated[:3, :3] = 2 * np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    assert size_scale(rotated) == pytest.approx(2)
    flat = np.diag([3.0, 0.5, 0.0, 1.0])
    assert size_scale(flat) == pytest.approx(3)
