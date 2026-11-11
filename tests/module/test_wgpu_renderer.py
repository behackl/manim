"""The wgpu renderer draws manim's frames with the native renderer (manim._native)."""

from __future__ import annotations

import numpy as np
import pytest

from manim import (
    BLUE,
    DOWN,
    LEFT,
    RED,
    RIGHT,
    UP,
    Camera,
    Circle,
    ColorField,
    Dot,
    ImageMobject,
    ImageMobjectFromCamera,
    MultiCamera,
    PointLight,
    Scene,
    Sphere,
    Square,
    ThreeDCamera,
    tempconfig,
)
from manim.renderer.frame import FrameBuilder

native = pytest.importorskip("manim._native")

from manim.renderer.cairo import CairoRenderer  # noqa: E402
from manim.renderer.wgpu.convert import (  # noqa: E402
    CapabilityError,
    Converter,
    NativeOptions,
    native_camera,
)
from manim.renderer.wgpu.renderer import WgpuRenderer  # noqa: E402

W, H = 320, 180


def _frame(mobjects, camera=None, lights=()):
    return FrameBuilder(W, H).build(
        Camera() if camera is None else camera, mobjects, lights, ambient_light=0.25
    )


def _pixels(renderer_class, mobjects, camera=None, lights=()):
    with renderer_class() as renderer:
        return renderer.render(*_frame(mobjects, camera, lights)).pixels().astype(int)


def _shapes():
    return [
        Square(2, color=RED, fill_opacity=1).shift(2 * LEFT),
        Circle(1.2, color=BLUE, stroke_width=8).shift(RIGHT),
    ]


def test_flat_frames_match_cairo_up_to_antialiasing():
    wgpu = _pixels(WgpuRenderer, _shapes())
    cairo = _pixels(CairoRenderer, _shapes())
    assert wgpu.shape == cairo.shape == (H, W, 4)
    differing = np.abs(wgpu - cairo).max(axis=-1) > 16
    assert differing.mean() < 0.01  # edges only


def test_camera_views_show_what_their_camera_sees():
    # A red square far below the frame, seen by the camera of a view shown
    # above the frame's center.
    square = Square(1, color=RED, fill_opacity=1).shift(20 * DOWN)
    inner = Camera(frame_width=4, frame_height=2.25)
    inner.frame.move_to(square)
    view = ImageMobjectFromCamera(inner).scale_to_fit_width(4).shift(2 * UP)
    camera = MultiCamera()
    camera.add_image_mobject_from_camera(view)
    pixels = _pixels(WgpuRenderer, [square, view], camera)
    # The square fills the middle of the view (2 units above the center of a
    # frame 8 units high).
    row = round(H / 2 - 2 * H / 8)
    np.testing.assert_allclose(pixels[row, W // 2, :3], RED.to_int_rgb(), atol=2)
    assert not pixels[H - 5, 5, :3].any()


def test_a_three_d_camera_draws_meshes_in_perspective():
    camera = ThreeDCamera()
    camera.set_phi(60 * np.pi / 180)
    camera.set_theta(-45 * np.pi / 180)
    light = PointLight([-7, -9, 10])
    pixels = _pixels(WgpuRenderer, [Sphere(radius=1.5)], camera, [light])
    lit = pixels[..., :3].max(axis=-1) > 30
    assert lit[H // 2, W // 2]
    assert 0.05 < lit.mean() < 0.5


def test_lights_shade_meshes_and_without_lights_nothing_is_shaded():
    camera = ThreeDCamera()
    camera.set_phi(60 * np.pi / 180)
    sphere = Sphere(radius=1.5)
    unlit = _pixels(WgpuRenderer, [sphere], camera)
    lit = _pixels(WgpuRenderer, [sphere], camera, [PointLight([0, -6, 6])])
    moved = _pixels(WgpuRenderer, [sphere], camera, [PointLight([0, 6, 6])])
    # Without lights: the ambient light only, the same everywhere on the sphere.
    inside = unlit[H // 2 - 10 : H // 2 + 10, W // 2 - 10 : W // 2 + 10, :3]
    assert np.ptp(inside.reshape(-1, 3), axis=0).max() <= 2
    assert not np.array_equal(lit, unlit)
    assert not np.array_equal(lit, moved)


def test_paints_become_native_colours():
    gradient = Square(2).set_fill([RED, BLUE], opacity=1).set_stroke(width=0)
    pixels = _pixels(WgpuRenderer, [gradient])
    cairo = _pixels(CairoRenderer, [gradient])
    middle = pixels[H // 2, W // 2 - 30 : W // 2 + 30, :3]
    # A gradient: the colours change across the square, as Cairo draws it.
    assert np.ptp(middle, axis=0).max() > 30
    assert np.abs(pixels[H // 2, W // 2] - cairo[H // 2, W // 2]).max() <= 12


def test_lit_paths_have_the_colour_the_other_renderers_give_them():
    from manim.material import Pbr

    camera = ThreeDCamera()
    camera.set_phi(50 * np.pi / 180)
    card = Square(3, fill_color=BLUE, fill_opacity=1, stroke_width=0)
    card.set_material(Pbr())
    light = PointLight([2, -4, 5])
    wgpu = _pixels(WgpuRenderer, [card], camera, [light])
    cairo = _pixels(CairoRenderer, [card], camera, [light])
    assert np.abs(wgpu[H // 2, W // 2, :3] - cairo[H // 2, W // 2, :3]).max() <= 3
    assert tuple(wgpu[H // 2, W // 2, :3]) != tuple(BLUE.to_int_rgb())


def test_unchanged_snapshots_give_the_same_native_objects(monkeypatch):
    # The native renderer skips a subtree that is the same object as last time
    # (it compares in Rust; the group's children read back as new wrappers).
    from manim.renderer.wgpu import convert

    groups = []
    group = native.RGroup
    monkeypatch.setattr(
        convert.native,
        "RGroup",
        lambda **kwargs: groups.append(kwargs["children"]) or group(**kwargs),
    )
    square = Square(fill_opacity=1)
    builder = FrameBuilder(W, H)
    converter = Converter()
    for _ in range(2):
        converter.root(*builder.build(Camera(), [square]))
    assert groups[0][0] is groups[1][0]
    square.shift(RIGHT)
    converter.root(*builder.build(Camera(), [square]))
    moved, before = groups[2][0], groups[1][0]
    assert moved is not before
    # Only the points changed: the native fill keeps its version.
    assert moved.version("fill") == before.version("fill")
    assert moved.version("points") != before.version("points")


@pytest.mark.parametrize(
    "mobject",
    [
        ImageMobject(np.full((4, 4, 4), 255, dtype=np.uint8)),
        Dot().fix_in_frame(),
        Square().set_fill(
            ColorField(np.ones((2, 2, 4)), [[-1, 1, 0], [1, 1, 0], [-1, -1, 0]]),
            opacity=1,
        ),
    ],
    ids=["image", "fixed in frame", "colour field"],
)
def test_what_the_native_renderer_cannot_draw_raises(mobject):
    with pytest.raises(CapabilityError), WgpuRenderer() as renderer:
        renderer.render(*_frame([mobject]))


def test_a_flat_camera_is_orthographic_and_a_three_d_one_perspective():
    flat = native_camera(Camera()._state())
    assert flat.field_of_view is None
    assert flat.frame_height == pytest.approx(Camera().frame_height)
    three_d = ThreeDCamera()
    perspective = native_camera(three_d._state())
    assert perspective.field_of_view is not None
    assert perspective.focus_distance == pytest.approx(three_d.get_focal_distance())


def test_options_are_part_of_the_cache_identity():
    from manim.renderer.backends import Wgpu

    assert Wgpu().cache_identity == Wgpu(NativeOptions()).cache_identity
    assert Wgpu(NativeOptions(msaa_samples=1)).cache_identity != Wgpu().cache_identity


def test_scenes_render_with_the_wgpu_renderer():
    with tempconfig(
        {"renderer": "wgpu", "dry_run": True, "pixel_width": W, "pixel_height": H}
    ):
        scene = Scene()
        assert isinstance(scene.renderer, WgpuRenderer)
        scene.add(Square(color=RED, fill_opacity=1))
        image = np.asarray(scene.get_image())
    assert image.shape == (H, W, 4)
    assert image[H // 2, W // 2, 0] > 200


def test_a_moving_mesh_keeps_its_normal_accumulator(monkeypatch):
    from manim.renderer import _mesh
    from manim.renderer.wgpu import convert

    made = []
    original = _mesh.NormalAccumulator
    monkeypatch.setattr(
        convert, "NormalAccumulator", lambda *args: made.append(1) or original(*args)
    )
    sphere = Sphere(radius=1.5, resolution=(12, 6))
    builder = FrameBuilder(W, H)
    converter = Converter()
    for _ in range(3):
        converter.root(*builder.build(ThreeDCamera(), [sphere]))
        sphere.rotate(0.4, RIGHT)
    assert len(made) == 1
