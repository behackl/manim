"""A small 2D physics world that runs while a scene renders.

No library changes: a :class:`World` is driven by one scene updater
(:meth:`World.attach`), steps itself at a fixed rate whatever the frame rate,
and moves the mobjects bound to its bodies after each frame's steps.

What it does:

- **Balls** (:meth:`World.ball`): circles with mass, restitution and a
  gravity scale, colliding with walls and with each other.
- **Walls** (:meth:`World.wall`, :meth:`World.box`, :meth:`World.ring`):
  polylines that balls bounce off. :meth:`World.move_wall` moves one (its
  points, e.g. every step from an ``on_step`` callback); a moving wall hits
  balls with its own speed.
- **Hits**: every contact harder than ``World.hit_speed`` is logged as a
  :class:`Hit` with its exact time, and passed to ``on_hit`` callbacks: for
  sounds, sparks, damage.

Usage::

    class Bounce(Scene):
        def construct(self):
            world = World(gravity=9.8 * DOWN)
            world.box(-4, 4, -7, 7)
            dot = Dot(radius=0.3).move_to(UP * 3)
            world.ball(dot, velocity=2 * RIGHT, restitution=0.9)
            world.attach(self)
            self.add(dot)
            self.wait(10)

Scene time and world time are the same; the world only runs forward
(seeking would need its state per play; not done here).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Hit:
    """A contact: when, which ball, what it hit (a wall index or another
    ball's index, see ``kind``), where, and how fast it closed in along the
    normal."""

    time: float
    ball: int
    kind: str  # "wall" or "ball"
    other: int
    point: np.ndarray
    normal: np.ndarray
    speed: float


class World:
    """Balls and walls in the plane of the frame (x, y in scene units).

    Parameters
    ----------
    gravity
        Acceleration, a 3D vector (z is ignored).
    rate
        Physics steps per second. Fixed, so a simulation does not depend on
        the frame rate.
    hit_speed
        Contacts closing in faster than this are :class:`Hit` events.
    """

    def __init__(self, gravity=(0.0, -9.8, 0.0), rate: int = 600, hit_speed: float = 0.2) -> None:
        self.gravity = np.asarray(gravity, dtype=float)[:2]
        self.dt = 1.0 / rate
        self.hit_speed = hit_speed
        self.time = 0.0
        self._ahead = 0.0
        # Balls: one row each.
        self.position = np.zeros((0, 2))
        self.velocity = np.zeros((0, 2))
        self.radius = np.zeros(0)
        self.mass = np.zeros(0)
        self.restitution = np.zeros(0)
        self.gravity_scale = np.zeros(0)
        self.active = np.zeros(0, dtype=bool)
        self._mobjects: list = []
        # Walls: segments, each from a polyline with an index.
        self._a = np.zeros((0, 2))
        self._b = np.zeros((0, 2))
        self._wall_of = np.zeros(0, dtype=int)
        self._closed: list[bool] = []
        #: The velocity of every segment's points (moving walls).
        self._va = np.zeros((0, 2))
        self._vb = np.zeros((0, 2))
        self._wall_restitution: list[float] = []
        self.hits: list[Hit] = []
        self._on_hit: list[Callable[[Hit], None]] = []
        self._on_step: list[Callable[[World], None]] = []

    # -- building ------------------------------------------------------------

    def ball(self, mobject=None, *, position=None, velocity=(0, 0, 0), radius=None,
             mass: float = 1.0, restitution: float = 0.9, gravity_scale: float = 1.0,
             active: bool = True) -> int:
        """Adds a ball; returns its index. ``mobject`` (optional) is moved
        with it: its centre follows the ball. Position and radius default to
        the mobject's centre and half its width."""
        if position is None:
            position = mobject.get_center() if mobject is not None else (0, 0, 0)
        if radius is None:
            radius = mobject.width / 2 if mobject is not None else 0.1
        self.position = np.vstack([self.position, np.asarray(position, float)[:2]])
        self.velocity = np.vstack([self.velocity, np.asarray(velocity, float)[:2]])
        self.radius = np.append(self.radius, radius)
        self.mass = np.append(self.mass, mass)
        self.restitution = np.append(self.restitution, restitution)
        self.gravity_scale = np.append(self.gravity_scale, gravity_scale)
        self.active = np.append(self.active, active)
        self._mobjects.append(mobject)
        return len(self.radius) - 1

    def wall(self, points, *, closed: bool = False, restitution: float = 1.0) -> int:
        """Adds a static polyline through ``points`` (scene coordinates);
        returns its index. Balls bounce off both sides."""
        p = np.asarray(points, dtype=float)[:, :2]
        a, b = (p, np.roll(p, -1, 0)) if closed else (p[:-1], p[1:])
        index = len(self._wall_restitution)
        self._a = np.vstack([self._a, a])
        self._b = np.vstack([self._b, b])
        self._va = np.vstack([self._va, np.zeros_like(a)])
        self._vb = np.vstack([self._vb, np.zeros_like(a)])
        self._wall_of = np.append(self._wall_of, np.full(len(a), index))
        self._wall_restitution.append(restitution)
        self._closed.append(closed)
        return index

    def move_wall(self, index: int, points) -> None:
        """Moves wall ``index`` to ``points`` (as many as it was made with).
        Called every step, the wall's speed is part of its bounces."""
        p = np.asarray(points, dtype=float)[:, :2]
        a, b = (p, np.roll(p, -1, 0)) if self._closed[index] else (p[:-1], p[1:])
        rows = self._wall_of == index
        self._va[rows] = (a - self._a[rows]) / self.dt
        self._vb[rows] = (b - self._b[rows]) / self.dt
        self._a[rows], self._b[rows] = a, b

    def remove_segments(self, index: int, keep) -> None:
        """Keeps only the segments of wall ``index`` where ``keep`` (one bool
        per segment) is true: to open a gap in a wall."""
        rows = np.flatnonzero(self._wall_of == index)
        drop = rows[~np.asarray(keep, dtype=bool)]
        mask = np.ones(len(self._a), dtype=bool)
        mask[drop] = False
        self._a, self._b, self._va, self._vb, self._wall_of = (
            v[mask] for v in (self._a, self._b, self._va, self._vb, self._wall_of))

    def box(self, left: float, right: float, bottom: float, top: float, **kwargs) -> int:
        return self.wall([(left, bottom), (right, bottom), (right, top), (left, top)],
                         closed=True, **kwargs)

    def ring(self, center=(0, 0, 0), radius: float = 1.0, segments: int = 128, **kwargs) -> int:
        angles = np.linspace(0, 2 * np.pi, segments, endpoint=False)
        c = np.asarray(center, float)[:2]
        return self.wall(c + radius * np.c_[np.cos(angles), np.sin(angles)], closed=True, **kwargs)

    def on_hit(self, callback: Callable[[Hit], None]) -> None:
        """Calls ``callback(hit)`` for every :class:`Hit`, at the end of the
        step it happened in."""
        self._on_hit.append(callback)

    def on_step(self, callback: Callable[[World], None]) -> None:
        """Calls ``callback(world)`` after every physics step: for forces of
        one's own (change ``world.velocity``) or walls that move."""
        self._on_step.append(callback)

    def attach(self, scene) -> World:
        """Runs the world with ``scene``'s time: one scene updater advances it
        by each frame's time and moves the bound mobjects."""
        scene.add_updater(self.advance)
        self._sync()
        return self

    # -- running -------------------------------------------------------------

    def advance(self, dt: float) -> None:
        """Advances the world by ``dt`` seconds in whole steps; the remainder
        carries over to the next call."""
        self._ahead += dt
        while self._ahead >= self.dt - 1e-12:
            self.step()
            self._ahead -= self.dt
        self._sync()

    def step(self) -> None:
        """One fixed step: gravity, motion, then contacts."""
        dt, live = self.dt, self.active
        self.velocity[live] += dt * self.gravity * self.gravity_scale[live, None]
        self.position[live] += dt * self.velocity[live]
        self.time += dt
        self._pending: list[Hit] = []
        self._walls()
        self._balls()
        # Callbacks run after the contacts, so they may change the world
        # (open a wall, add a ball) without upsetting the step.
        for hit in self._pending:
            for callback in self._on_hit:
                callback(hit)
        for callback in self._on_step:
            callback(self)

    def _walls(self) -> None:
        if not len(self._a) or not self.active.any():
            return
        balls = np.flatnonzero(self.active)
        p = self.position[balls]
        # The closest point of every segment to every ball.
        ab = self._b - self._a
        t = np.einsum("bsk,sk->bs", p[:, None] - self._a, ab) / np.maximum(
            np.einsum("sk,sk->s", ab, ab), 1e-12)
        closest = self._a + np.clip(t, 0, 1)[..., None] * ab
        offset = p[:, None] - closest
        dist = np.linalg.norm(offset, axis=2)
        touching = dist < self.radius[balls, None]
        for n, s in zip(*np.nonzero(touching)):
            # Only the deepest contact of a ball per wall, so a ball resting
            # on a joint is not pushed twice.
            wall = self._wall_of[s]
            same = touching[n] & (self._wall_of == wall)
            if s != np.flatnonzero(same)[np.argmin(dist[n, same])]:
                continue
            i = balls[n]
            normal = offset[n, s] / max(dist[n, s], 1e-12)
            self.position[i] += normal * (self.radius[i] - dist[n, s])
            q = float(np.clip(t[n, s], 0, 1))
            wall_velocity = self._va[s] + q * (self._vb[s] - self._va[s])
            closing = -float((self.velocity[i] - wall_velocity) @ normal)
            if closing > 0:
                e = self.restitution[i] * self._wall_restitution[wall]
                self.velocity[i] += (1 + e) * closing * normal
                self._hit(i, "wall", int(wall), closest[n, s], normal, closing)

    def _balls(self) -> None:
        live = np.flatnonzero(self.active)
        if len(live) < 2:
            return
        d = self.position[live, None] - self.position[live]
        dist = np.linalg.norm(d, axis=2)
        reach = self.radius[live, None] + self.radius[live]
        for n, m in zip(*np.nonzero(np.triu(dist < reach, 1))):
            i, j = live[n], live[m]
            normal = d[n, m] / max(dist[n, m], 1e-12)
            mi, mj = self.mass[i], self.mass[j]
            push = (reach[n, m] - dist[n, m]) / (mi + mj)
            self.position[i] += normal * push * mj
            self.position[j] -= normal * push * mi
            closing = -float((self.velocity[i] - self.velocity[j]) @ normal)
            if closing > 0:
                e = min(self.restitution[i], self.restitution[j])
                impulse = (1 + e) * closing / (1 / mi + 1 / mj)
                self.velocity[i] += impulse / mi * normal
                self.velocity[j] -= impulse / mj * normal
                point = self.position[j] + normal * self.radius[j]
                self._hit(int(i), "ball", int(j), point, normal, closing)

    def _hit(self, ball, kind, other, point, normal, speed) -> None:
        if speed < self.hit_speed:
            return
        hit = Hit(self.time, int(ball), kind, other, np.array(point), np.array(normal), speed)
        self.hits.append(hit)
        self._pending.append(hit)

    def _sync(self) -> None:
        for i, mobject in enumerate(self._mobjects):
            if mobject is not None:
                x, y = self.position[i]
                mobject.move_to((x, y, mobject.get_center()[2]))
