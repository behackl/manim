"""A pure-numpy stand-in for the parts of numpy-quaternion manim uses
(``Transform`` and the wgpu converter), for Pyodide, which has no build of it.
"""

from __future__ import annotations

import numpy as np

__all__ = ["as_rotation_matrix", "from_rotation_matrix", "one", "quaternion"]


class quaternion:  # noqa: N801 (numpy-quaternion's name)
    __slots__ = ("components",)

    def __init__(self, w: float = 1.0, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        self.components = np.array([w, x, y, z], dtype=float)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, quaternion) and bool(
            np.array_equal(self.components, other.components)
        )

    def __hash__(self) -> int:
        return hash(self.components.tobytes())

    def __repr__(self) -> str:
        return "quaternion({}, {}, {}, {})".format(*self.components)


one = quaternion()


def as_rotation_matrix(q: quaternion) -> np.ndarray:
    w, x, y, z = q.components / np.linalg.norm(q.components)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def from_rotation_matrix(m: np.ndarray) -> quaternion:
    m = np.asarray(m, dtype=float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 2 * np.sqrt(trace + 1)
        w, x, y, z = s / 4, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2])
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2 * np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2])
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s
    else:
        s = 2 * np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1])
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4
    return quaternion(w, x, y, z)
