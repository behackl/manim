"""Meshes keep their vertices and are placed by a matrix; ``points`` are the placed
vertices, and everything that reads or writes points works as before.
"""

from __future__ import annotations

import copy

import numpy as np
import pytest

from manim import (
    DOWN,
    LEFT,
    OUT,
    PI,
    RIGHT,
    UP,
    Cube,
    Group,
    Mobject,
    Rotate,
    Sphere,
    Square,
    Surface,
    Transform,
)
from manim.mobject.three_d.mesh import MeshMobject
from manim.renderer.extract import snapshot
from manim.renderer.snapshot import placed_points
from manim.utils.hashing import get_hash_from_play_call
from manim.utils.paths import path_along_arc, path_along_circles, spiral_path
from manim.utils.versioned_fields import field_version


def _sphere():
    return Sphere(resolution=(8, 6))


MOVES = {
    "shift": lambda m: m.shift(2 * RIGHT + UP),
    "scale": lambda m: m.scale(1.5),
    "rotate": lambda m: m.rotate(0.7, [1, 2, 3]),
    "stretch": lambda m: m.stretch(2, 0),
    "flip": lambda m: m.flip(RIGHT),
    "apply_matrix": lambda m: m.apply_matrix([[1, 0.5, 0], [0, 1, 0], [0, 0, 2]]),
    "shear": lambda m: m.rotate(1.0, UP).stretch(1.6, 0),
}


@pytest.mark.parametrize("move", MOVES.values(), ids=MOVES.keys())
def test_moves_change_the_matrix_and_keep_the_vertices(move):
    mesh, reference = _sphere(), _sphere()
    vertices = mesh.vertices
    move(mesh)
    assert mesh.vertices is vertices
    # The same points as mapping every point.
    reference.points = np.array(reference.points)  # a plain points array
    expected = Mobject()
    expected.points = np.array(reference.points)
    move(expected)
    np.testing.assert_allclose(mesh.points, expected.points, atol=1e-12)


def test_assigning_points_sets_the_vertices_and_resets_the_matrix():
    mesh = _sphere().shift(UP).rotate(0.5)
    placed = np.array(mesh.points)
    mesh.points = placed + RIGHT
    np.testing.assert_allclose(mesh.vertices, placed + RIGHT)
    np.testing.assert_array_equal(mesh.matrix, np.identity(4))
    mesh.apply_function(lambda p: p + np.sin(p[0]) * OUT)
    np.testing.assert_array_equal(mesh.matrix, np.identity(4))


def test_the_points_version_changes_with_moves_and_assignments_only():
    mesh = _sphere()
    versions = [field_version(mesh, "points")]
    mesh.shift(UP)
    versions.append(field_version(mesh, "points"))
    mesh.points  # noqa: B018  (reading)
    mesh.get_center()
    versions.append(field_version(mesh, "points"))
    mesh.points = np.array(mesh.points) + RIGHT
    versions.append(field_version(mesh, "points"))
    assert versions[0] != versions[1]
    assert versions[1] == versions[2]
    assert versions[2] != versions[3]
    # Copies have their own versions, equal at first.
    twin = mesh.copy()
    assert field_version(twin, "points") == versions[3]
    twin.shift(UP)
    assert field_version(mesh, "points") == versions[3]
    assert field_version(twin, "points") != versions[3]


def test_copies_share_vertices_and_placed_points_and_move_apart():
    mesh = _sphere().shift(UP)
    placed = mesh.points
    for twin in (mesh.copy(), copy.copy(mesh), copy.deepcopy(mesh)):
        assert twin.vertices is mesh.vertices
        assert twin.points is placed
        twin.shift(RIGHT)
        np.testing.assert_allclose(mesh.points, placed)


def test_the_play_cache_hash_ignores_the_placed_points():
    class _Scene:
        camera = None

    first, second = _sphere().shift(UP), _sphere().shift(UP)
    first.points  # noqa: B018  computes and keeps the placed points
    assert "_placed" in first.__dict__
    assert "_placed" not in second.__dict__
    identity = {
        "backend": "cairo",
        "encoder_fingerprint": "encoder-token",
        "renderer_state": (),
    }
    assert get_hash_from_play_call(_Scene(), None, [], [first], **identity) == (
        get_hash_from_play_call(_Scene(), None, [], [second], **identity)
    )


@pytest.mark.parametrize(
    "matrix",
    [np.identity(3), np.ones((4, 4)), np.full((4, 4), np.nan), "a matrix"],
    ids=["3x3", "not affine", "not finite", "not a matrix"],
)
def test_only_finite_affine_4x4_matrices_can_be_assigned(matrix):
    mesh = _sphere()
    with pytest.raises(ValueError):
        mesh.matrix = matrix


def test_only_meshes_have_a_transform_in_their_snapshot():
    square = Square()
    square.matrix = "user metadata"
    assert snapshot(square).transform is None
    mesh = _sphere()
    assert snapshot(mesh).transform is None
    mesh.shift(UP)
    node = snapshot(mesh)
    np.testing.assert_array_equal(node.transform, mesh.matrix)
    assert node.payload.points is mesh.vertices
    np.testing.assert_allclose(
        placed_points(node.payload.points, node.transform), mesh.points
    )
    # Moving changes the transform slot only, not the geometry.
    before = snapshot(mesh)
    mesh.rotate(0.4)
    after = snapshot(mesh)
    assert after.versions["geometry"] == before.versions["geometry"]
    assert after.versions["transform"] != before.versions["transform"]


def test_surfaces_are_rebuilt_where_they_are():
    surface = Surface(lambda u, v: [u, v, u * v], resolution=4).shift(3 * UP)
    surface.rotate(0.5)
    placed = np.array(surface.points)
    surface.set_fill_by_checkerboard("#FF0000", "#0000FF")
    center = surface.get_center()
    np.testing.assert_allclose(center, (placed.min(0) + placed.max(0)) / 2)
    wire = surface.get_wireframe()
    np.testing.assert_allclose(wire.get_center(), center, atol=1e-12)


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
    mesh, reference = _sphere().shift(DOWN), Mobject()
    reference.points = np.array(mesh.points)
    animation = make(mesh)
    animation.begin()
    vertices = mesh.vertices
    for alpha in (0.3, 0.7, 1.0):
        animation.interpolate(alpha)
        assert mesh.vertices is vertices
    # The points the path gives, at an intermediate progress too.
    start, end = animation.starting_mobject, animation.target_copy
    path = animation.path_func
    for alpha in (0.3, 0.7):
        animation.interpolate(alpha)
        progress = animation.rate_func(alpha)
        expected = path(start.points, end.points, progress)
        np.testing.assert_allclose(mesh.points, expected, atol=1e-12)


def test_paths_with_a_center_per_point_interpolate_the_points():
    start = _sphere()
    end = start.copy().shift(RIGHT)
    centers = np.array(start.points) ** 2
    path = path_along_circles(1, centers)
    moving = start.copy()
    moving.interpolate(start, end, 0.5, path)
    np.testing.assert_allclose(
        moving.points, path(start.points, end.points, 0.5), atol=1e-12
    )


def test_meshes_made_apart_interpolate_their_points():
    start, end = _sphere(), _sphere().shift(UP)
    assert start.vertices is not end.vertices
    moving = start.copy()
    moving.interpolate(start, end, 0.5, path_along_arc(PI / 2))
    expected = path_along_arc(PI / 2)(start.points, end.points, 0.5)
    np.testing.assert_allclose(moving.points, expected, atol=1e-12)


def test_repainting_samples_the_placed_mesh_without_baking_its_placement() -> None:
    from manim import BLUE, RED, LinearGradient

    mesh = _sphere().rotate(PI).shift(UP)
    vertices, matrix = mesh.vertices, mesh.matrix
    baked = _sphere()
    baked.points = mesh.points
    gradient = LinearGradient([RED, BLUE], direction=RIGHT)
    for obj in (mesh, baked):
        obj.set_fill(gradient).set_stroke(gradient).fade(0.25)
    np.testing.assert_allclose(mesh.rgbas, baked.rgbas)
    np.testing.assert_allclose(mesh.stroke_rgbas, baked.stroke_rgbas)
    assert mesh.vertices is vertices
    assert mesh.matrix is matrix


def test_become_takes_vertices_and_placement():
    mesh, other = _sphere(), _sphere().rotate(0.4).shift(UP)
    mesh.become(other)
    assert mesh.vertices is other.vertices
    np.testing.assert_array_equal(mesh.matrix, other.matrix)
    np.testing.assert_allclose(mesh.points, other.points)


def test_families_with_meshes_move_as_a_whole():
    def family():
        return Group(Square(), _sphere().shift(RIGHT), Cube().shift(LEFT))

    group = family()
    group.rotate(0.8, UP, about_point=OUT).scale(0.5)
    # The same as mapping every point of every member.
    reference = family()
    for mob in reference.family_members_with_points():
        mob.points = np.array(mob.points)  # a mesh's points without a placement
    flat = Mobject()
    flat.add(*reference.family_members_with_points())
    for mob in flat.submobjects:
        if isinstance(mob, MeshMobject):
            assert np.array_equal(mob.matrix, np.identity(4))
    expected = []
    center = family().get_center()
    for mob in family().family_members_with_points():
        points = np.array(mob.points)
        plain = Mobject()
        plain.points = points
        plain.rotate(0.8, UP, about_point=OUT)
        expected.append(np.array(plain.points))
    # Scale about the rotated group's centre.
    rotated = Mobject()
    rotated.points = np.concatenate(expected)
    scale_center = rotated.get_center()
    for mob, points in zip(group.family_members_with_points(), expected, strict=True):
        np.testing.assert_allclose(
            mob.points, scale_center + 0.5 * (points - scale_center), atol=1e-9
        )
    assert center is not None


def test_meshes_and_point_clouds_store_no_placed_points():
    from manim import PMobject

    for placed in (Sphere(), PMobject().add_points(np.zeros((3, 3)))):
        assert "points" not in vars(placed)
