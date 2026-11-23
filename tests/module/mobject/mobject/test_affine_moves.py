"""Moves that are affine maps reach a mobject placed by a matrix as one map; every
other mobject, and subclasses that override how points are mapped, move as before.
"""

from __future__ import annotations

import numpy as np
import pytest

from manim import DOWN, LEFT, OUT, RIGHT, UP, Mobject, Square
from manim.utils.space_ops import rotation_matrix


class _Placed(Mobject):
    """A mobject that keeps its placement as an affine map, as meshes will."""

    _placed_by_matrix = True

    def __init__(self) -> None:
        super().__init__()
        self.points = np.array([[1.0, 0, 0], [0, 2, 0], [0, 0, 3], [1, 1, 1]])
        self.local = np.array(self.points)
        self.linear = np.identity(3)
        self.offset = np.zeros(3)
        self.maps: list[tuple[np.ndarray | None, np.ndarray]] = []

    def _apply_affine(self, linear, offset):
        self.maps.append((linear, offset))
        if linear is not None:
            self.linear = linear @ self.linear
            self.offset = linear @ self.offset
        self.offset = self.offset + offset
        # Its points follow, as a placed mobject's world points do.
        self.points = self.local @ self.linear.T + self.offset


def _moves():
    return {
        "shift": lambda m: m.shift(2 * RIGHT, UP),
        "scale": lambda m: m.scale(1.7),
        "scale about a point": lambda m: m.scale(-0.5, about_point=[1, 2, 3]),
        "rotate": lambda m: m.rotate(0.7, [1, 2, 3]),
        "rotate about an edge": lambda m: m.rotate(1.1, about_edge=DOWN + LEFT),
        "flip": lambda m: m.flip(RIGHT),
        "stretch": lambda m: m.stretch(2.5, 1),
        "apply_matrix": lambda m: m.apply_matrix([[1, 0.6, 0], [0, 1, 0], [0, 0, 2]]),
        "apply_matrix 2x2": lambda m: m.apply_matrix([[1, 0.6], [0, 1]]),
    }


@pytest.mark.parametrize("move", _moves().values(), ids=_moves().keys())
def test_affine_moves_reach_placed_mobjects_as_one_map(move):
    placed, plain = _Placed(), Mobject()
    plain.points = np.array(placed.points)
    move(placed)
    move(plain)
    # One map each time, and the same points as mapping them one by one.
    assert len(placed.maps) == 1
    np.testing.assert_allclose(placed.points, plain.points, atol=1e-12)


@pytest.mark.parametrize("move", _moves().values(), ids=_moves().keys())
def test_affine_moves_of_a_group_map_its_placed_members(move):
    placed, square = _Placed(), Square()
    alone, square_alone = _Placed(), Square()
    family = Mobject()
    family.add(placed, square)
    move(family)
    # About the group's centre: the same as moving the two in one group of copies.
    reference = Mobject()
    reference.add(alone, square_alone)
    move(reference)
    np.testing.assert_allclose(placed.points, alone.points, atol=1e-12)
    np.testing.assert_allclose(square.points, square_alone.points, atol=1e-12)
    assert len(placed.maps) == 1


def test_functions_that_are_not_linear_map_the_points():
    placed = _Placed()
    placed.apply_function(lambda p: p + np.sin(p[0]) * OUT)
    assert placed.maps == []


def test_the_map_composes_with_earlier_ones():
    placed = _Placed()
    placed.rotate(0.5, about_point=[0, 0, 0]).shift(RIGHT).scale(2, about_point=UP)
    linear, offset = placed.linear, placed.offset
    expected = 2 * rotation_matrix(0.5, OUT)
    np.testing.assert_allclose(linear, expected, atol=1e-12)
    np.testing.assert_allclose(offset, 2 * RIGHT - UP, atol=1e-12)


class _OldStyle(Mobject):
    """A subclass that overrides how points are mapped, with the old signature."""

    def __init__(self) -> None:
        super().__init__()
        self.points = np.array([[1.0, 0, 0], [0, 1, 0]])
        self.calls = 0

    def apply_points_function_about_point(
        self, func, about_point=None, about_edge=None
    ):
        self.calls += 1
        return super().apply_points_function_about_point(func, about_point, about_edge)


@pytest.mark.parametrize(
    "move",
    [
        lambda m: m.scale(2),
        lambda m: m.rotate(0.3),
        lambda m: m.stretch(2, 0),
        lambda m: m.apply_matrix(np.identity(3)),
    ],
    ids=["scale", "rotate", "stretch", "apply_matrix"],
)
def test_subclasses_overriding_the_point_mapping_are_called_as_before(move):
    mob = _OldStyle()
    plain = Mobject()
    plain.points = np.array(mob.points)
    move(mob)
    move(plain)
    assert mob.calls == 1
    np.testing.assert_allclose(mob.points, plain.points)


def test_a_mobject_that_says_it_is_placed_must_implement_it():
    class Broken(Mobject):
        _placed_by_matrix = True

    broken = Broken()
    broken.points = np.array([[1.0, 0, 0]])
    with pytest.raises(NotImplementedError, match="_apply_affine"):
        broken.shift(RIGHT)
