"""The OpenGL renderer keeps a mesh's vertex buffers while what they are made from
stays, and the frames are those of a renderer that keeps nothing.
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
    PointLight,
    Sphere,
    Square,
    ThreeDCamera,
)
from manim.renderer.frame import FrameBuilder
from manim.renderer.opengl.renderer import OpenGLRenderer

W, H = 160, 90


def _camera(theta=-45):
    camera = ThreeDCamera()
    camera.set_phi(60 * DEGREES)
    camera.set_theta(theta * DEGREES)
    return camera


def _draw(renderer, builder, camera, mobjects, lights=()):
    frame = builder.build(camera, [*lights, *mobjects], ambient_light=0.2)
    return renderer.render(*frame).pixels().astype(int)


def _fresh(camera, mobjects, lights=()):
    with closing(OpenGLRenderer()) as renderer:
        return _draw(renderer, FrameBuilder(W, H), camera, mobjects, lights)


def _made(renderer):
    return renderer._snapshot_drawing._meshes.made


def test_unchanged_meshes_keep_their_buffers_and_changes_rebuild_them():
    sphere = Sphere(resolution=(8, 6))
    cone = Cone(resolution=(6, 6)).shift(2 * RIGHT)
    builder, camera = FrameBuilder(W, H), _camera()
    # Each frame drawn by a renderer that keeps its buffers, and the state of
    # the meshes and camera it was drawn from (compared after it closed).
    frames = []
    with closing(OpenGLRenderer()) as renderer:
        _draw(renderer, builder, camera, [sphere, cone])
        first = _made(renderer)
        assert first > 0
        # Nothing changed, the camera turned: the buffers stay.
        camera.set_theta(10 * DEGREES)
        frames.append(_draw(renderer, builder, camera, [sphere, cone]))
        assert _made(renderer) == first
        # A change of colors makes new buffers for that mesh only; a move keeps
        # them (the shader places the mesh).
        sphere.set_opacity(0.6)
        frames.append(_draw(renderer, builder, camera, [sphere, cone]))
        assert _made(renderer) == first + 1
        cone.shift(UP)
        frames.append(_draw(renderer, builder, camera, [sphere, cone]))
        assert _made(renderer) == first + 1
    states = [
        (Sphere(resolution=(8, 6)), Cone(resolution=(6, 6)).shift(2 * RIGHT)),
        (
            Sphere(resolution=(8, 6)).set_opacity(0.6),
            Cone(resolution=(6, 6)).shift(2 * RIGHT),
        ),
        (
            Sphere(resolution=(8, 6)).set_opacity(0.6),
            Cone(resolution=(6, 6)).shift(2 * RIGHT + UP),
        ),
    ]
    for frame, state in zip(frames, states, strict=True):
        np.testing.assert_array_equal(frame, _fresh(camera, list(state)))


def test_buffers_of_meshes_no_longer_drawn_are_freed():
    builder, camera = FrameBuilder(W, H), _camera()
    with closing(OpenGLRenderer()) as renderer:
        meshes = renderer._snapshot_drawing._meshes
        _draw(renderer, builder, camera, [Sphere(resolution=(4, 4)) for _ in range(5)])
        assert len(meshes._current) == 5
        # Two frames without them (paths only): the cache ages on its own.
        for _ in range(2):
            _draw(renderer, builder, camera, [Square()])
        assert not meshes._current
        assert not meshes._previous


@pytest.mark.parametrize("turn", [False, True], ids=["still", "camera turned"])
def test_meshes_with_a_fixed_orientation_are_drawn_as_without_kept_buffers(turn):
    def oriented():
        return (
            Sphere(radius=0.6, resolution=(8, 6))
            .shift(2 * RIGHT)
            .rotate(0.9)
            .fix_orientation()
        )

    builder, camera = FrameBuilder(W, H), _camera()
    sphere = oriented()
    with closing(OpenGLRenderer()) as renderer:
        _draw(renderer, builder, camera, [sphere])
        if turn:
            camera.set_theta(20 * DEGREES)
        warm = _draw(renderer, builder, camera, [sphere])
    # The same mesh in a renderer that drew nothing before.
    np.testing.assert_array_equal(warm, _fresh(camera, [oriented()]))
    assert warm[..., :3].any()


def test_each_mesh_is_drawn_with_its_own_material():
    from manim.appearance.material import PbrMaterial

    def sphere(roughness, x):
        mob = Sphere(radius=0.8, resolution=(16, 10)).shift(x * RIGHT)
        return mob.set_material(PbrMaterial(roughness=roughness))

    builder, camera = FrameBuilder(W, H), _camera()
    lights = [PointLight([0, -6, 6])]
    with closing(OpenGLRenderer()) as renderer:
        both = _draw(
            renderer, builder, camera, [sphere(0.1, -2), sphere(0.9, 2)], lights
        )
    # Compared after the renderer closed.
    shiny_alone = _fresh(camera, [sphere(0.1, -2)], lights)
    rough_alone = _fresh(camera, [sphere(0.9, 2)], lights)
    left, right = slice(0, W // 2), slice(W // 2, W)
    # Drawn after the shiny one, the rough sphere is drawn as on its own.
    np.testing.assert_array_equal(both[:, right], rough_alone[:, right])
    np.testing.assert_array_equal(both[:, left], shiny_alone[:, left])
    # And the two materials do look different (at the same place).
    shiny_right = _fresh(camera, [sphere(0.1, 2)], lights)
    assert not np.array_equal(shiny_right[:, right], rough_alone[:, right])


def test_lights_and_materials_are_those_of_each_mesh_and_frame():
    from manim.appearance.material import PbrMaterial, UnlitMaterial

    rough = Sphere(radius=0.8, resolution=(12, 8)).shift(2 * LEFT)
    shiny = Sphere(radius=0.8, resolution=(12, 8)).set_material(
        PbrMaterial(roughness=0.1)
    )
    flat = Sphere(radius=0.8, resolution=(12, 8)).shift(2 * RIGHT)
    flat.set_material(UnlitMaterial())
    meshes = [rough, shiny, flat]
    builder, camera = FrameBuilder(W, H), _camera()
    positions = ([0, -6, 6], [6, 0, 6])
    with closing(OpenGLRenderer()) as renderer:
        drawn = [
            _draw(renderer, builder, camera, meshes, [PointLight(position)])
            for position in positions
        ]
    for frame, position in zip(drawn, positions, strict=True):
        np.testing.assert_array_equal(
            frame, _fresh(camera, meshes, [PointLight(position)])
        )


def test_a_second_open_renderer_keeps_its_uniforms():
    # Shader programs are cached by name for one context: a renderer opened while
    # another holds the cache gets a new program from every lookup. It must still
    # draw with the uniforms it set once per frame (Scene.get_image has a renderer
    # of its own beside the frame renderer).
    sphere = Sphere(resolution=(8, 6))
    with closing(OpenGLRenderer()) as first:
        _draw(first, FrameBuilder(W, H), _camera(theta=60), [sphere])
        builder, camera = FrameBuilder(W, H), _camera()
        with closing(OpenGLRenderer()) as second:
            _draw(second, builder, camera, [sphere])
            camera.set_theta(10 * DEGREES)
            turned = _draw(second, builder, camera, [sphere])
    np.testing.assert_array_equal(turned, _fresh(camera, [sphere]))
