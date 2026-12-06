"""Mobjects placed by a matrix: points kept where they were made, and a 4x4 affine
matrix that takes them to the scene.

Moves (shift, rotate, scale, stretch, apply_matrix) then change only the matrix, so
a renderer can keep what it made from the points and draw it placed anew (see
:attr:`.RNode.transform`). :class:`.MeshMobject` (``vertices``) and
:class:`.PMobject` (``local_points``) are placed this way.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, ClassVar

import numpy as np

from manim.mobject.mobject import Mobject
from manim.utils.paths import _is_affine_path
from manim.utils.versioned_fields import (
    _NEXT_VERSION,
    ArrayField,
    Field,
    _freeze,
    _Owner,
)

_IDENTITY = _freeze(np.identity(4), np.float64)
#: The origin and the unit points: an affine map is known by where they go.
_FRAME = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])


class _PlacedPoints(Field[Any]):
    """The ``points`` of a mobject placed by a matrix: its local points (the field
    named ``local``) placed by its ``matrix``.

    Reading gives the placed points, a read-only array kept until the local points or
    the matrix change (and shared with copies). Assigning sets the local points and
    resets the matrix, so code that writes points (``apply_function``, generic
    interpolation, updaters) works as for any mobject. The field version of
    ``points`` changes with that of either.
    """

    computed = True

    def __init__(self, local: str) -> None:
        self.local = local

    def __get__(self, obj: Any, owner: type | None = None) -> Any:
        if obj is None:
            return self
        attributes = obj.__dict__
        local, matrix = attributes[self.local], attributes["matrix"]
        if matrix is _IDENTITY:
            return local
        kept = attributes.get("_placed")
        if kept is not None and kept[0] is local and kept[1] is matrix:
            return kept[2]
        placed = _Owner(local.shape, dtype=np.float64)
        np.dot(local, matrix[:3, :3].T, out=placed)
        placed += matrix[:3, 3]
        placed.flags.writeable = False
        placed = placed.view(np.ndarray)
        attributes["_placed"] = (local, matrix, placed)
        return placed

    def __set__(self, obj: Any, value: Any) -> None:
        setattr(obj, self.local, value)
        obj.matrix = _IDENTITY


class _PlacementField(ArrayField[np.ndarray]):
    """The local points and the ``matrix``: assigning one also gives ``points`` a new
    version, so readers of ``field_version(mobject, "points")`` see moves.
    """

    def __set__(self, obj: object, value: Any) -> None:
        attributes = obj.__dict__
        before = attributes.get("_field_versions", {}).get(self.name)
        super().__set__(obj, value)
        versions = attributes["_field_versions"]
        if versions.get(self.name) != before:
            versions["points"] = _NEXT_VERSION()


class _Matrix(_PlacementField):
    """``matrix``: a 4x4 affine matrix (last row ``0, 0, 0, 1``), finite.

    Assigned values are checked; moves (:meth:`_MatrixPlaced._apply_affine`) store
    their result without the check, as it is affine by construction.
    """

    def __set__(self, obj: object, value: Any) -> None:
        if value is not _IDENTITY:
            matrix = np.asarray(value, dtype=np.float64)
            if (
                matrix.shape != (4, 4)
                or not np.all(np.isfinite(matrix))
                or not np.array_equal(matrix[3], [0.0, 0.0, 0.0, 1.0])
            ):
                raise ValueError(
                    f"The matrix of a {type(obj).__name__} is a finite 4x4 affine "
                    f"matrix with the last row (0, 0, 0, 1); got {value!r}."
                )
            if np.array_equal(matrix, _IDENTITY):
                value = _IDENTITY
        super().__set__(obj, value)

    def store(self, obj: object, matrix: np.ndarray) -> None:
        """Store an affine ``matrix`` that was made from one without checking it,
        as :class:`_PlacementField` does; the identity as the shared identity.
        """
        _PlacementField.__set__(self, obj, matrix)


_MATRIX = _Matrix(np.float64)


class _MatrixPlaced(Mobject):
    """A mobject whose points are its local points (the field :attr:`_local`)
    placed by :attr:`matrix`.

    A subclass declares the local field (``_PlacementField``) and ``points =
    _PlacedPoints(<its name>)``, and assigns both fields in ``__init__`` before
    calling ``super().__init__``.
    """

    _placed_by_matrix = True
    # The placed points are computed from the local points and the matrix: copies
    # share them, and the play cache's key leaves them out.
    _shared_on_copy = frozenset({"_placed"})
    _hash_excluded_attributes = frozenset({"_placed"})
    #: The name of the field of the local points.
    _local: ClassVar[str]
    #: Where the mobject is: the 4x4 affine matrix that takes its local points to
    #: :attr:`points`. Shifting, rotating, scaling, stretching and applying a matrix
    #: change only this.
    matrix: ArrayField[np.ndarray] = _MATRIX

    def _local_points(self) -> np.ndarray:
        local: np.ndarray = self.__dict__[self._local]
        return local

    def get_num_points(self) -> int:
        # As many as local points: counting does not need them placed.
        return len(self._local_points())

    def has_points(self) -> bool:
        return len(self._local_points()) > 0

    def _apply_affine(self, linear: np.ndarray | None, offset: np.ndarray) -> None:
        if linear is None and not offset.any():
            return
        matrix = np.array(self.matrix)
        if linear is not None:
            matrix[:3] = linear @ matrix[:3]
        matrix[:3, 3] += offset
        _MATRIX.store(self, matrix)

    def _take_points(self, mobject: Mobject) -> None:
        if isinstance(mobject, _MatrixPlaced) and mobject._local == self._local:
            setattr(self, self._local, mobject._local_points())
            self.matrix = mobject.matrix
        else:
            super()._take_points(mobject)

    def _interpolate_placement(
        self,
        mobject1: Mobject,
        mobject2: Mobject,
        alpha: float,
        path_func: Callable[..., Any],
    ) -> bool:
        """Between two placements of the same local points along a path that moves
        every point by one affine map, interpolate only the matrix: by where the
        path takes the origin and the unit points. Returns whether it did.
        """
        if not (
            isinstance(mobject1, _MatrixPlaced)
            and isinstance(mobject2, _MatrixPlaced)
            and mobject1._local == mobject2._local == self._local
            and mobject1._local_points() is mobject2._local_points()
            and _is_affine_path(path_func)
        ):
            return False
        setattr(self, self._local, mobject1._local_points())
        start, end = mobject1.matrix, mobject2.matrix
        if alpha == 1 or start is end:
            self.matrix = end
        elif alpha == 0:
            self.matrix = start
        else:
            frame = path_func(
                _FRAME @ start[:3, :3].T + start[:3, 3],
                _FRAME @ end[:3, :3].T + end[:3, 3],
                alpha,
            )
            matrix = np.identity(4)
            matrix[:3, 3] = frame[0]
            matrix[:3, :3] = (frame[1:] - frame[0]).T
            self.matrix = matrix
        return True
