"""Renderers place meshes by their snapshot's transform: a moved mesh is drawn where
the same mesh with those points as its own (no transform) is drawn.
"""

from __future__ import annotations

from contextlib import closing

import numpy as np
import pytest

from manim import (
    DEGREES,
    LEFT,
    RIGHT,
    UP,
    Cone,
    Group,
    PointLight,
    Sphere,
    ThreeDCamera,
    tempconfig,
)
from manim.renderer.frame import FrameBuilder
from tests.helpers.plain_renderer import PlainRenderer

W, H = 160, 90
RENDERERS = pytest.mark.parametrize("renderer", ["cairo", "opengl"])


def _camera(theta=-45):
    camera = ThreeDCamera()
    camera.set_phi(60 * DEGREES)
    camera.set_theta(theta * DEGREES)
    return camera


def _renderer(name):
    if name == "cairo":
        from manim.renderer.cairo import CairoRenderer

        return CairoRenderer()
    from manim.renderer.opengl.renderer import OpenGLRenderer

    return OpenGLRenderer()


def _draw(name, mobjects, camera=None, lights=()):
    with closing(_renderer(name)) as renderer:
        frame = FrameBuilder(W, H).build(
            camera or _camera(), [*lights, *mobjects], ambient_light=0.2
        )
        return renderer.render(*frame).pixels().astype(int)


def _assert_drawn_alike(a, b):
    """The shader places meshes in float32, the world-point twin is placed in
    float64: a few pixels may differ by 1/255, nothing more.
    """
    difference = np.abs(a - b).max(axis=-1)
    assert difference.max() <= 1, difference.max()
    assert (difference > 0).sum() <= 0.001 * difference.size


def _world_twin(mesh):
    """The same mesh with its placed points as its own (no transform)."""
    twin = mesh.copy()
    for part in twin.get_family():
        if hasattr(part, "matrix"):
            part.points = np.array(part.points)
    return twin


PLACEMENTS = {
    "shift and turn": lambda m: m.shift(RIGHT + UP).rotate(0.7, [1, 2, 3]),
    "shear": lambda m: m.rotate(1.0, UP).stretch(1.6, 0),
    "mirror": lambda m: m.flip(RIGHT).scale(-0.8),
    "stretched": lambda m: m.stretch(2.75, 0),
}


@RENDERERS
@pytest.mark.parametrize("place", PLACEMENTS.values(), ids=PLACEMENTS.keys())
def test_a_placed_mesh_is_drawn_as_its_world_points(renderer, place):
    mesh = place(Sphere(radius=0.8, resolution=(12, 8)))
    assert not np.array_equal(mesh.matrix, np.identity(4))
    lights = [PointLight([0, -6, 6])]
    placed = _draw(renderer, [mesh], lights=lights)
    world = _draw(renderer, [_world_twin(mesh)], lights=lights)
    _assert_drawn_alike(placed, world)
    assert placed[..., :3].any()


@RENDERERS
@pytest.mark.parametrize("turn", [False, True], ids=["still", "camera turned"])
def test_placed_meshes_with_a_fixed_orientation_are_drawn_as_their_world_points(
    renderer, turn
):
    def oriented():
        return Cone(resolution=(8, 6)).shift(2 * RIGHT).rotate(0.9).fix_orientation()

    mesh = oriented()
    camera = _camera()
    with closing(_renderer(renderer)) as warm:
        builder = FrameBuilder(W, H)
        warm.render(*builder.build(camera, [mesh]))
        if turn:
            camera.set_theta(20 * DEGREES)
        drawn = warm.render(*builder.build(camera, [mesh])).pixels().astype(int)
    world = _draw(renderer, [_world_twin(oriented())], camera)
    _assert_drawn_alike(drawn, world)


@RENDERERS
def test_meshes_moved_after_being_drawn_are_drawn_where_they_are(renderer):
    sphere = Sphere(radius=0.8, resolution=(12, 8))
    camera = _camera()
    lights = [PointLight([0, -6, 6])]
    with closing(_renderer(renderer)) as warm:
        builder = FrameBuilder(W, H)
        warm.render(*builder.build(camera, [*lights, sphere], ambient_light=0.2))
        sphere.shift(LEFT).rotate(0.5, UP)
        moved = warm.render(
            *builder.build(camera, [*lights, sphere], ambient_light=0.2)
        ).pixels()
    _assert_drawn_alike(
        moved.astype(int), _draw(renderer, [_world_twin(sphere)], camera, lights)
    )


def test_cairo_does_not_light_faces_without_area_when_placed():
    # A face whose corners lie on a line has no area and no normal: only the
    # ambient light reaches it. Placed, its corners are a rounding error off the
    # line; its normal must still come from the corners where the mesh was made.
    from manim.mobject.three_d.mesh import MeshMobject
    from manim.renderer.cairo._mesh_faces import mesh_faces
    from manim.renderer.extract import snapshot
    from manim.renderer.protocol import LightState

    points = np.array(
        [[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [1, 1, 0.3], [0, 0, 1]]
    )
    triangles = np.array([[0, 1, 2], [3, 4, 5]])
    lights = [LightState(np.array([0.0, -6, 6]), (1.0, 1.0, 1.0), 50.0)]
    camera = _camera().state()

    def line_color(mesh):
        faces = mesh_faces(snapshot(mesh), camera, (W, H), lights, (0.2, 0.2, 0.2))
        # The face of the first triangle: its corners are the line's points.
        line = [f for f in faces if np.allclose(f.payload.points[0], mesh.points[0])]
        return np.asarray(line[0].payload.fill.rgba)

    flat = MeshMobject(points=points, triangles=triangles)
    ambient_only = line_color(flat)
    # Whether rounding leaves the placed corners off the line depends on the
    # rotation: try many.
    for angle in np.linspace(0.1, 3.0, 30):
        for axis in ([1, 2, 3], [0.2, 1, 0.5], [1, 0, 1]):
            placed = MeshMobject(points=points, triangles=triangles)
            placed.rotate(angle, axis)
            np.testing.assert_allclose(line_color(placed), ambient_only, atol=1e-12)


def test_a_renderer_written_against_the_contract_places_meshes():
    sphere = Sphere(radius=0.5, resolution=(6, 4)).shift(2 * RIGHT + UP)
    with tempconfig({"dry_run": True}):
        from manim import Camera

        nodes, config = FrameBuilder(W, H).build(Camera(), [sphere])
    renderer = PlainRenderer(shade=200)
    pixels = renderer.render(nodes, config).pixels()
    drawn = np.argwhere(pixels[..., 0] == 200)
    # Drawn around (2, 1) in scene units: right of and above the middle.
    middle = drawn.mean(axis=0)
    assert middle[1] > W / 2 + 10
    assert middle[0] < H / 2 - 5


def test_meshes_in_groups_are_drawn_as_their_world_points():
    group = Group(Sphere(radius=0.5, resolution=(8, 6)), Cone(resolution=(6, 6)))
    group.arrange(RIGHT).rotate(0.6, UP).scale(0.8)
    for renderer in ("cairo", "opengl"):
        _assert_drawn_alike(
            _draw(renderer, [group]), _draw(renderer, [_world_twin(group)])
        )


@pytest.mark.parametrize("place", PLACEMENTS.values(), ids=PLACEMENTS.keys())
def test_opengl_placing_meshes_on_the_cpu_gives_the_world_points_exactly(
    place, monkeypatch
):
    from manim.renderer.opengl._drawing import SnapshotDrawing

    monkeypatch.setattr(SnapshotDrawing, "place_meshes_on_cpu", True)
    mesh = place(Sphere(radius=0.8, resolution=(12, 8)))
    lights = [PointLight([0, -6, 6])]
    np.testing.assert_array_equal(
        _draw("opengl", [mesh], lights=lights),
        _draw("opengl", [_world_twin(mesh)], lights=lights),
    )


def test_opengl_keeps_the_buffers_of_a_moving_mesh():
    from manim.renderer.opengl.renderer import OpenGLRenderer

    sphere = Sphere(radius=0.8, resolution=(12, 8))
    camera = _camera()
    with closing(OpenGLRenderer()) as renderer:
        builder = FrameBuilder(W, H)
        for _ in range(4):
            renderer.render(*builder.build(camera, [sphere]))
            sphere.rotate(0.3, UP).shift(0.1 * RIGHT)
        assert renderer._snapshot_drawing._meshes.made == 1


def test_opengl_places_flattened_meshes_on_the_cpu():
    # A placement that maps the mesh onto a plane has no normals to turn.
    flat = Sphere(radius=0.8, resolution=(12, 8)).stretch(0, 2).rotate(0.6, RIGHT)
    lights = [PointLight([0, -6, 6])]
    _assert_drawn_alike(
        _draw("opengl", [flat], lights=lights),
        _draw("opengl", [_world_twin(flat)], lights=lights),
    )


@pytest.mark.parametrize("turn", [False, True], ids=["still", "camera turned"])
def test_opengl_places_fixed_orientation_meshes_alike_in_the_shader_and_on_the_cpu(
    turn, monkeypatch
):
    from manim.renderer.opengl._drawing import SnapshotDrawing
    from manim.renderer.opengl.renderer import OpenGLRenderer

    def frame(on_cpu):
        monkeypatch.setattr(SnapshotDrawing, "place_meshes_on_cpu", on_cpu)
        cone = Cone(resolution=(8, 6)).shift(2 * RIGHT).rotate(0.9).fix_orientation()
        camera = _camera()
        with closing(OpenGLRenderer()) as renderer:
            builder = FrameBuilder(W, H)
            renderer.render(*builder.build(camera, [cone]))
            if turn:
                camera.set_theta(20 * DEGREES)
            return renderer.render(*builder.build(camera, [cone])).pixels().astype(int)

    shader, cpu = frame(False), frame(True)
    _assert_drawn_alike(shader, cpu)
    assert shader[..., :3].any()


def test_opengl_on_the_cpu_draws_a_moving_mesh_where_it_is(monkeypatch):
    from manim.renderer.opengl._drawing import SnapshotDrawing
    from manim.renderer.opengl.renderer import OpenGLRenderer

    monkeypatch.setattr(SnapshotDrawing, "place_meshes_on_cpu", True)
    sphere = Sphere(radius=0.8, resolution=(12, 8))
    camera = _camera()
    with closing(OpenGLRenderer()) as renderer:
        builder = FrameBuilder(W, H)
        renderer.render(*builder.build(camera, [sphere]))
        sphere.shift(LEFT).rotate(0.5, UP)
        moved = renderer.render(*builder.build(camera, [sphere])).pixels()
        # Placed on the CPU, a moved mesh gets new buffers.
        assert renderer._snapshot_drawing._meshes.made == 2
    np.testing.assert_array_equal(
        moved.astype(int), _draw("opengl", [_world_twin(sphere)], camera)
    )


def test_local_normals_without_a_direction_are_zero_for_the_shader():
    from manim.mobject.three_d.mesh import MeshMobject
    from manim.renderer.extract import snapshot
    from manim.renderer.opengl._drawing import _NormalCache

    # A triangle without area: its corners have no normal.
    flat = MeshMobject(
        points=np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0]]),
        triangles=np.array([[0, 1, 2]]),
    ).rotate(0.7, RIGHT)
    node = snapshot(flat)
    np.testing.assert_array_equal(_NormalCache().local(node, node.payload), 0)
