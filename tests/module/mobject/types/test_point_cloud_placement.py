"""Point clouds keep their local points and are placed by a matrix, as meshes are;
``points`` are the placed points, and everything that reads or writes points works
as before.
"""

from __future__ import annotations

import copy
from contextlib import closing

import numpy as np
import pytest

from manim import (
    DOWN,
    LEFT,
    PI,
    RIGHT,
    UP,
    Camera,
    Group,
    Mobject,
    PGroup,
    PMobject,
    PointCloudDot,
    Rotate,
    Transform,
)
from manim.renderer.extract import snapshot
from manim.renderer.frame import FrameBuilder
from manim.renderer.snapshot import placed_points
from manim.utils.paths import path_along_circles, spiral_path
from manim.utils.versioned_fields import field_version


def _cloud():
    cloud = PMobject(stroke_width=4)
    rng = np.random.default_rng(0)
    cloud.add_points(np.c_[rng.uniform(-1, 1, (50, 2)), np.zeros(50)])
    return cloud


MOVES = {
    "shift": lambda m: m.shift(2 * RIGHT + UP),
    "scale": lambda m: m.scale(1.5),
    "rotate": lambda m: m.rotate(0.7, [1, 2, 3]),
    "stretch": lambda m: m.stretch(2, 0),
    "flip": lambda m: m.flip(RIGHT),
    "apply_matrix": lambda m: m.apply_matrix([[1, 0.5, 0], [0, 1, 0], [0, 0, 2]]),
}


@pytest.mark.parametrize("move", MOVES.values(), ids=MOVES.keys())
def test_moves_change_the_matrix_and_keep_the_local_points(move):
    cloud = _cloud()
    local = cloud.local_points
    expected = Mobject()
    expected.points = np.array(cloud.points)
    move(cloud)
    move(expected)
    assert cloud.local_points is local
    np.testing.assert_allclose(cloud.points, expected.points, atol=1e-12)


def test_assigning_points_sets_the_local_points_and_resets_the_matrix():
    cloud = _cloud().shift(UP).rotate(0.5)
    placed = np.array(cloud.points)
    cloud.points = placed + RIGHT
    np.testing.assert_allclose(cloud.local_points, placed + RIGHT)
    np.testing.assert_array_equal(cloud.matrix, np.identity(4))


def test_adding_points_adds_them_where_the_cloud_is():
    cloud = _cloud().shift(2 * RIGHT)
    cloud.add_points([[5.0, 5, 0]])
    np.testing.assert_allclose(cloud.points[-1], [5, 5, 0])
    assert len(cloud.rgbas) == len(cloud.points) == cloud.get_num_points() == 51


def test_the_points_version_changes_with_moves():
    cloud = _cloud()
    before = field_version(cloud, "points")
    cloud.shift(UP)
    assert field_version(cloud, "points") != before


def test_copies_share_local_points_and_placed_points():
    cloud = _cloud().shift(UP)
    placed = cloud.points
    for twin in (cloud.copy(), copy.copy(cloud), copy.deepcopy(cloud)):
        assert twin.local_points is cloud.local_points
        assert twin.points is placed
        twin.shift(RIGHT)
        np.testing.assert_allclose(cloud.points, placed)


def test_a_moved_cloud_carries_its_transform_in_the_snapshot():
    cloud = _cloud()
    assert snapshot(cloud).transform is None
    cloud.shift(UP).rotate(0.3)
    node = snapshot(cloud)
    assert node.payload.points is cloud.local_points
    np.testing.assert_allclose(
        placed_points(node.payload.points, node.transform), cloud.points
    )
    before = snapshot(cloud)
    cloud.shift(RIGHT)
    after = snapshot(cloud)
    assert after.versions["geometry"] == before.versions["geometry"]
    assert after.versions["transform"] != before.versions["transform"]


ANIMATIONS = {
    "move": lambda m: Transform(m, m.copy().shift(2 * RIGHT).rotate(0.6)),
    "arc": lambda m: Transform(m, m.copy().shift(2 * RIGHT), path_arc=PI / 2),
    "spiral": lambda m: Transform(
        m, m.copy().shift(2 * RIGHT), path_func=spiral_path(PI / 3)
    ),
    "rotate": lambda m: Rotate(m, PI / 3, about_point=LEFT),
}


@pytest.mark.parametrize("make", ANIMATIONS.values(), ids=ANIMATIONS.keys())
def test_animations_of_placements_interpolate_the_matrix(make):
    cloud = _cloud().shift(DOWN)
    animation = make(cloud)
    animation.begin()
    local = cloud.local_points
    start, end = animation.starting_mobject, animation.target_copy
    for alpha in (0.3, 0.7, 1.0):
        animation.interpolate(alpha)
        assert cloud.local_points is local
        expected = animation.path_func(
            start.points, end.points, animation.rate_func(alpha)
        )
        np.testing.assert_allclose(cloud.points, expected, atol=1e-12)


def test_paths_with_a_center_per_point_interpolate_the_points():
    start = _cloud()
    end = start.copy().shift(RIGHT)
    path = path_along_circles(1, np.array(start.points) ** 2)
    moving = start.copy()
    moving.interpolate(start, end, 0.5, path)
    np.testing.assert_allclose(
        moving.points, path(start.points, end.points, 0.5), atol=1e-12
    )


def test_become_takes_local_points_and_placement():
    cloud, other = _cloud(), _cloud().rotate(0.4).shift(UP)
    cloud.become(other)
    assert cloud.local_points is other.local_points
    np.testing.assert_array_equal(cloud.matrix, other.matrix)


def test_point_cloud_subclasses_and_groups_are_placed_by_a_matrix():
    dot = PointCloudDot(center=2 * RIGHT, radius=0.5, density=10)
    np.testing.assert_allclose(dot.get_center(), 2 * RIGHT, atol=0.1)
    group = PGroup(dot, _cloud())
    group.shift(UP)
    for member in group.family_members_with_points():
        assert not np.array_equal(member.matrix, np.identity(4))
    np.testing.assert_allclose(dot.get_center(), 2 * RIGHT + UP, atol=0.1)
    # Thinning and filtering work on the placed points.
    dot.thin_out(2)
    np.testing.assert_allclose(dot.get_center(), 2 * RIGHT + UP, atol=0.1)
    dot.filter_out(lambda p: p[0] > 2)
    assert (dot.points[:, 0] <= 2 + 1e-9).all()
    assert len(dot.rgbas) == len(dot.points)


@pytest.mark.parametrize("renderer", ["cairo", "opengl"])
def test_a_placed_cloud_is_drawn_as_its_world_points(renderer):
    def draw(mobject):
        if renderer == "cairo":
            from manim.renderer.cairo import CairoRenderer as Renderer
        else:
            from manim.renderer.opengl.renderer import OpenGLRenderer as Renderer
        with closing(Renderer()) as r:
            frame = FrameBuilder(160, 90).build(Camera(), [mobject])
            return r.render(*frame).pixels().astype(int)

    cloud = _cloud().shift(2 * RIGHT + UP).rotate(0.7).scale(1.3)
    twin = cloud.copy()
    twin.points = np.array(cloud.points)
    assert np.array_equal(twin.matrix, np.identity(4))
    placed, world = draw(cloud), draw(twin)
    assert placed[..., :3].any()
    np.testing.assert_array_equal(placed, world)


def test_a_placed_cloud_with_a_fixed_orientation_is_drawn_where_cairo_draws_it():
    # OpenGL places the cloud in its shader, then shifts it with its projected
    # center; Cairo places it on the CPU.
    from manim import DEGREES, ThreeDCamera
    from manim.renderer.cairo import CairoRenderer
    from manim.renderer.opengl.renderer import OpenGLRenderer

    cloud = _cloud().shift(2 * RIGHT).rotate(0.9).fix_orientation()
    camera = ThreeDCamera()
    camera.set_phi(60 * DEGREES)
    camera.set_theta(-45 * DEGREES)
    centres = []
    for Renderer in (CairoRenderer, OpenGLRenderer):
        with closing(Renderer()) as r:
            frame = FrameBuilder(160, 90).build(camera, [cloud])
            lit = r.render(*frame).pixels()[..., :3].max(-1) > 0
        assert lit.sum() > 50
        centres.append(np.argwhere(lit).mean(axis=0))
    np.testing.assert_allclose(*centres, atol=1.5)


@pytest.mark.parametrize("renderer", ["cairo", "opengl"])
def test_one_color_for_every_point_is_drawn_as_one_per_point(renderer):
    if renderer == "cairo":
        from manim.renderer.cairo import CairoRenderer as Renderer
    else:
        from manim.renderer.opengl.renderer import OpenGLRenderer as Renderer

    def draw(rgbas):
        cloud = _cloud()
        cloud.rgbas = rgbas
        with closing(Renderer()) as r:
            frame = FrameBuilder(160, 90).build(Camera(), [cloud])
            return r.render(*frame).pixels().astype(int)

    color = [0.9, 0.3, 0.6, 1.0]
    one = draw([color])
    assert one[..., :3].max() > 200
    np.testing.assert_array_equal(one, draw(np.tile(color, (50, 1))))


def test_point_clouds_in_groups_move_with_the_group():
    cloud = _cloud()
    group = Group(cloud, _cloud().shift(LEFT))
    group.rotate(0.5, about_point=UP)
    reference = Mobject()
    reference.points = np.array(_cloud().points)
    reference.rotate(0.5, about_point=UP)
    np.testing.assert_allclose(cloud.points, reference.points, atol=1e-12)


def test_fading_a_cloud_makes_its_points_transparent():
    from manim import FadeIn

    cloud = _cloud()
    cloud.rgbas = [[1, 0.4, 0.7, 0.8]]
    faded = cloud.copy().fade(0.75)
    np.testing.assert_allclose(faded.rgbas[:, 3], 0.2)
    np.testing.assert_allclose(faded.rgbas[:, :3], cloud.rgbas[:, :3])
    animation = FadeIn(cloud)
    animation.begin()
    animation.interpolate(0.0)
    assert cloud.rgbas[0, 3] == pytest.approx(0)
    animation.interpolate(0.5)
    assert 0 < cloud.rgbas[0, 3] < 0.8
    animation.interpolate(1.0)
    assert cloud.rgbas[0, 3] == pytest.approx(0.8)


def test_animations_that_keep_the_colors_keep_the_color_array():
    # A new array every frame would be a new version: renderers would take the
    # cloud's points anew while it only moves.
    cloud = _cloud()
    animation = Transform(cloud, cloud.copy().shift(RIGHT))
    animation.begin()
    animation.interpolate(0.3)
    versions = field_version(cloud, "rgbas")
    for alpha in (0.5, 0.8):
        animation.interpolate(alpha)
        assert field_version(cloud, "rgbas") == versions


@pytest.mark.parametrize(
    "points",
    [
        np.random.default_rng(1).normal(size=(9000, 3)),
        np.c_[np.random.default_rng(2).normal(size=(9000, 2)), np.zeros(9000)],
        np.c_[np.random.default_rng(3).normal(size=9000), np.zeros((9000, 2))],
    ],
    ids=["3d", "flat", "line"],
)
def test_critical_points_of_large_clouds_are_exact_without_placing_points(points):
    from manim import OUT, UL, PointCloud

    cloud = PointCloud(points)
    for move in (
        lambda m: m.rotate(0.3, [1, 2, 3]),
        lambda m: m.stretch(2, 0),
        lambda m: m.apply_matrix([[1, 0.5, 0], [0, 1, 0.2], [0, 0, 1]]),
        lambda m: m.shift(UP),
    ):
        move(cloud)
        placed = np.array(cloud.points)
        low, high = placed.min(axis=0), placed.max(axis=0)
        for direction in (UL, RIGHT + DOWN, OUT, np.zeros(3)):
            d = np.asarray(direction, dtype=float)
            expected = np.where(d < 0, low, np.where(d > 0, high, (low + high) / 2))
            np.testing.assert_allclose(
                cloud.get_critical_point(direction), expected, atol=1e-12
            )
    # The support is kept (and shared with copies): one hull per point set.
    assert cloud.copy().__dict__["_support"][1] is cloud.__dict__["_support"][1]
