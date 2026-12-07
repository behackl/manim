"""The wgpu renderer draws manim's frames with the native renderer (manim._native)."""

from __future__ import annotations

import numpy as np
import pytest

from manim import (
    BLUE,
    DOWN,
    IN,
    LEFT,
    OUT,
    RED,
    RIGHT,
    UP,
    YELLOW,
    Camera,
    Circle,
    ColorField,
    Dot,
    ImageMobject,
    ImageMobjectFromCamera,
    ManimColor,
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
    # The lights of a frame are its mobjects' lights.
    return FrameBuilder(W, H).build(
        Camera() if camera is None else camera,
        [*lights, *mobjects],
        ambient_light=0.25,
    )


def _pixels(renderer_class, mobjects, camera=None, lights=()):
    from contextlib import closing

    with closing(renderer_class()) as renderer:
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


def test_meshes_hide_the_shapes_behind_them():
    # A red square behind a sphere, drawn after it: the sphere hides it where
    # they overlap, and shapes are drawn per sample over meshes.
    sphere = Sphere(radius=1.5).shift(OUT)
    square = Square(5, color=RED, fill_opacity=1).shift(IN)
    pixels = _pixels(WgpuRenderer, [sphere, square], lights=[PointLight([0, 0, 10])])
    red = (pixels[..., 0] > 150) & (pixels[..., 1] < 120)
    # 22.5 pixels a unit: the sphere's disc is about 34 pixels wide around the
    # centre, the square reaches 56 pixels from it.
    assert not red[H // 2 - 20 : H // 2 + 20, W // 2 - 20 : W // 2 + 20].any()
    assert red[H // 2 - 50, W // 2 + 50]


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


def test_paints_become_native_colors():
    gradient = Square(2).set_fill([RED, BLUE], opacity=1).set_stroke(width=0)
    pixels = _pixels(WgpuRenderer, [gradient])
    cairo = _pixels(CairoRenderer, [gradient])
    middle = pixels[H // 2, W // 2 - 30 : W // 2 + 30, :3]
    # A gradient: the colors change across the square, as Cairo draws it.
    assert np.ptp(middle, axis=0).max() > 30
    assert np.abs(pixels[H // 2, W // 2] - cairo[H // 2, W // 2]).max() <= 12


def test_lit_paths_have_the_color_the_other_renderers_give_them():
    from manim.appearance.material import PbrMaterial

    camera = ThreeDCamera()
    camera.set_phi(50 * np.pi / 180)
    card = Square(3, fill_color=BLUE, fill_opacity=1, stroke_width=0)
    card.set_material(PbrMaterial())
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
        Dot().fix_orientation(),
        Square().set_fill(
            ColorField(np.ones((2, 2, 4)), [[-1, 1, 0], [1, 1, 0], [-1, -1, 0]]),
            opacity=1,
        ),
    ],
    ids=["image", "fixed orientation", "color field"],
)
def test_what_the_native_renderer_cannot_draw_raises(mobject):
    with pytest.raises(CapabilityError), WgpuRenderer() as renderer:
        renderer.render(*_frame([mobject]))


def test_a_flat_camera_is_orthographic_and_a_three_d_one_perspective():
    flat = native_camera(Camera().state())
    assert flat.field_of_view is None
    assert flat.frame_height == pytest.approx(Camera().frame_height)
    three_d = ThreeDCamera()
    perspective = native_camera(three_d.state())
    assert perspective.field_of_view is not None
    assert perspective.focus_distance == pytest.approx(three_d.get_focal_distance())


def test_options_are_part_of_the_cache_identity():
    from manim.renderer.backends import Wgpu

    assert Wgpu().cache_identity == Wgpu(NativeOptions()).cache_identity
    assert Wgpu(NativeOptions(msaa_samples=1)).cache_identity != Wgpu().cache_identity


def test_effects_are_part_of_the_cache_identity():
    from manim.renderer.backends import Wgpu
    from manim.renderer.wgpu.effects import Bloom

    bloom = Wgpu(NativeOptions(effects=(Bloom(),)))
    assert bloom.cache_identity != Wgpu().cache_identity
    assert (
        bloom.cache_identity
        != Wgpu(NativeOptions(effects=(Bloom(intensity=1.0),))).cache_identity
    )


def test_effects_must_be_effects():
    from manim.renderer.wgpu.effects import Bloom, ShaderEffect

    assert NativeOptions(effects=[Bloom()]).effects == (Bloom(),)
    with pytest.raises(TypeError):
        NativeOptions(effects=(("bloom", 1.0, 0.5, 0.1, 1.0, 6),))
    with pytest.raises(ValueError):
        Bloom(levels=0)
    with pytest.raises(ValueError):
        ShaderEffect("", stage="nowhere")


@pytest.mark.parametrize("transport", ["objects", "packets"])
def test_tone_mapping_is_independent_of_mesh_opacity(transport):
    from contextlib import closing

    from manim import BLACK, PbrMaterial
    from manim.mobject.three_d.mesh import MeshMobject
    from manim.renderer.wgpu.convert import ToneMap

    card = MeshMobject(
        points=np.array(
            [[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]]
        ),
        triangles=np.array([[0, 1, 2], [0, 2, 3]]),
        color=BLACK,
        material=PbrMaterial(emissive=(1.0, 1.0, 1.0)),
    )
    builder = FrameBuilder(32, 32)
    camera = Camera(background_opacity=0.0)
    options = NativeOptions(
        msaa_samples=1, shadows=False, exposure=4.0, tone_map=ToneMap.REINHARD
    )

    def center(renderer):
        frame = builder.build(camera, [card], ambient_light=0.0)
        return renderer.render(*frame).pixels()[16, 16].astype(int)

    with closing(WgpuRenderer(options, transport)) as renderer:
        opaque = center(renderer)
        card.set_opacity(0.25)
        quarter = center(renderer)

    assert opaque[3] == 255 and abs(quarter[3] - 64) <= 1
    np.testing.assert_allclose(opaque[:3], [231] * 3, atol=2)
    np.testing.assert_allclose(quarter[:3], opaque[:3], atol=2)


def _glowing_sphere(options, transport="objects", *, background_opacity=1.0):
    from contextlib import closing

    from manim import ORANGE, PbrMaterial

    sphere = Sphere(radius=1).set_color(ORANGE)
    sphere.set_material(PbrMaterial(emissive=(3.0, 1.2, 0.3)))
    with closing(WgpuRenderer(options, transport)) as renderer:
        camera = ThreeDCamera(background_opacity=background_opacity)
        return renderer.render(*_frame([sphere], camera)).pixels().astype(int)


@pytest.mark.parametrize("background_opacity", [1.0, 0.5])
def test_bloom_spreads_bright_lit_surfaces_into_a_glow(background_opacity):
    from manim.renderer.wgpu.effects import Bloom

    plain = _glowing_sphere(NativeOptions(), background_opacity=background_opacity)
    bloom = _glowing_sphere(
        NativeOptions(effects=(Bloom(threshold=0.5, intensity=1.0),)),
        background_opacity=background_opacity,
    )
    # 22.5 pixels a unit: the sphere is about 45 pixels wide; 40 pixels to the
    # side of its centre is background, dark without bloom and lit by the halo.
    beside = (H // 2, W // 2 + 40)
    assert plain[beside][:3].max() < 5
    assert bloom[beside][:3].max() > 30
    expected_alpha = round(255 * background_opacity)
    assert abs(plain[beside][3] - expected_alpha) <= 1
    assert abs(bloom[beside][3] - expected_alpha) <= 1


def test_a_frame_effect_runs_on_the_frame():
    from manim.renderer.wgpu.effects import ShaderEffect

    red = ShaderEffect(
        """
        fn effect(uv: vec2<f32>, pixel: vec2<i32>) -> vec4<f32> {
            return vec4<f32>(value(0u), 0.0, 0.0, 1.0);
        }
        """,
        values=(1.0,),
    )
    pixels = _glowing_sphere(NativeOptions(effects=(red,)))
    assert (pixels[..., 0] > 250).all()
    assert (pixels[..., 1:3] < 5).all()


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


def test_moved_meshes_are_drawn_where_they_are():
    camera = ThreeDCamera()
    camera.set_phi(60 * np.pi / 180)
    light = PointLight([0, -6, 6])
    moved = Sphere(radius=1.0, resolution=(12, 8)).shift(2 * RIGHT).stretch(1.5, 1)
    twin = moved.copy()
    twin.points = np.array(twin.points)  # the same points, no transform
    placed = _pixels(WgpuRenderer, [moved], camera, [light])
    world = _pixels(WgpuRenderer, [twin], camera, [light])
    assert np.abs(placed - world).max() <= 1
    assert placed[..., :3].any()


def _cloud(points, rgbas, width=4):
    from manim import PMobject

    cloud = PMobject(stroke_width=width)
    cloud.points = np.asarray(points, dtype=float)
    cloud.rgbas = np.asarray(rgbas, dtype=float)
    return cloud


def _differing(wgpu, opengl, by=8):
    """The fraction of pixels whose colors differ by more than ``by`` levels."""
    return (np.abs(wgpu[..., :3] - opengl[..., :3]).max(-1) > by).mean()


@pytest.mark.parametrize("alpha", [1.0, 0.6])
def test_point_clouds_are_drawn_as_on_opengl(alpha):
    # Overlapping squares in many colors, opaque or translucent: drawn in the
    # cloud's order, blended as OpenGL blends them.
    from manim.renderer.opengl.renderer import OpenGLRenderer

    rng = np.random.default_rng(0)
    points = np.c_[rng.uniform(-6, 6, (3000, 2)), np.zeros(3000)]
    colors = np.c_[rng.uniform(0, 1, (3000, 3)), np.full(3000, alpha)]
    cloud = _cloud(points, colors, width=6)
    wgpu, opengl = _pixels(WgpuRenderer, [cloud]), _pixels(OpenGLRenderer, [cloud])
    assert (wgpu[..., :3].max(-1) > 20).mean() > 0.2
    # Up to a row or column where a square's edge lands on a pixel's centre (the
    # native compositor dithers: within a few levels).
    assert _differing(wgpu, opengl) < 0.002


@pytest.mark.parametrize("alpha", [1.0, 0.7])
def test_point_clouds_are_drawn_in_painters_order_with_shapes(alpha):
    # Translucent ones too, which are sorted with the shapes they share a plane
    # with.
    from manim.renderer.opengl.renderer import OpenGLRenderer

    points = np.c_[np.random.default_rng(1).uniform(-6, 6, (2000, 2)), np.zeros(2000)]
    back = Square(4, color=RED, fill_opacity=1).shift(2 * LEFT)
    front = Square(4, color=BLUE, fill_opacity=alpha).shift(2 * RIGHT)
    # One color for every point.
    scene = [back, _cloud(points, [[0.2, 1, 0.4, alpha]], width=6), front]
    wgpu, opengl = _pixels(WgpuRenderer, scene), _pixels(OpenGLRenderer, scene)
    assert _differing(wgpu, opengl) < 0.002
    # Green points show on the red square, and not on the blue one in front.
    green = np.array([51, 255, 102]) * alpha + RED.to_rgb() * 255 * (1 - alpha)
    white = (np.abs(wgpu[..., :3] - green) < 10).all(-1)
    # The squares span x in [-4, 0] and [0, 4]: columns 70 to 160 and 160 to 250.
    red = white[H // 2 - 20 : H // 2 + 20, W * 5 // 16 : W * 7 // 16]
    blue = white[H // 2 - 20 : H // 2 + 20, W * 9 // 16 : W * 11 // 16]
    assert red.mean() > 0.05
    assert not blue.any()


def test_point_clouds_become_one_native_cloud():
    cloud = _cloud([[0.0, 0, 0], [1.0, 0, 0]], [[1, 0, 0, 1]] * 2, width=4)
    converter = Converter()
    root, _ = converter.root(*_frame([cloud]))
    (made,) = [child for child in root.children if child.uid == cloud.uid]
    assert isinstance(made, native.RPointCloud)
    np.testing.assert_array_equal(made.positions, cloud.points.astype(np.float32))
    # One color for every point: sent once.
    np.testing.assert_array_equal(made.colors, [[1, 0, 0, 1]])
    assert made.size == 4


def _native_cloud(converter, frame, uid):
    root, _ = converter.root(*frame)
    (made,) = [child for child in root.children if child.uid == uid]
    return made


def test_a_moving_point_cloud_sends_only_its_transform():
    cloud = _cloud(np.random.default_rng(3).uniform(-2, 2, (100, 3)), [[1, 1, 1, 1]])
    converter = Converter()
    first = _native_cloud(converter, _frame([cloud]), cloud.uid)
    cloud.shift(RIGHT).rotate(0.4)
    moved = _native_cloud(converter, _frame([cloud]), cloud.uid)
    # The same points (their version), placed by the cloud's matrix.
    assert moved.version("positions") == first.version("positions")
    np.testing.assert_allclose(moved.transform, cloud.matrix)
    np.testing.assert_array_equal(moved.positions, first.positions)


def test_a_point_cloud_moved_back_is_drawn_where_it_was_made():
    points = np.random.default_rng(5).uniform(-2, 2, (200, 3)) * [1, 1, 0]
    cloud = _cloud(points, [[1, 1, 1, 1]], width=4)
    fresh = _pixels(WgpuRenderer, [cloud])
    with WgpuRenderer() as renderer:
        renderer.render(*_frame([cloud.shift(3 * RIGHT)]))
        back = renderer.render(*_frame([cloud.shift(3 * LEFT)])).pixels()
    np.testing.assert_array_equal(back.astype(int), fresh)


def test_a_point_cloud_that_only_moves_is_drawn_where_it_is_each_frame():
    # Only the matrix changes from frame to frame: the native renderer must see
    # it as a change, not hold the last frame.
    points = np.random.default_rng(6).uniform(-1, 1, (200, 3)) * [1, 1, 0]
    cloud = _cloud(points, [[1, 1, 1, 1]], width=4)
    with WgpuRenderer() as renderer:
        drawn = []
        for _ in range(3):
            drawn.append(renderer.render(*_frame([cloud])).pixels().astype(int))
            cloud.shift(RIGHT)
    lit = [np.argwhere(p[..., :3].max(-1) > 128)[:, 1].mean() for p in drawn]
    assert lit[0] < lit[1] < lit[2]


@pytest.mark.parametrize(
    "place",
    [
        lambda m: m.shift(2 * RIGHT + UP).rotate(0.7),
        lambda m: m.rotate(1.0, UP).stretch(1.6, 0),
        lambda m: m.flip(RIGHT).scale(-0.8),
    ],
    ids=["shift and turn", "shear", "mirror"],
)
def test_a_placed_point_cloud_is_drawn_as_its_world_points(place):
    points = np.random.default_rng(4).uniform(-2, 2, (400, 3)) * [1, 1, 0]
    cloud = place(_cloud(points, [[1, 0.5, 0.2, 1]], width=4))
    twin = cloud.copy()
    twin.points = np.array(cloud.points)
    assert not np.array_equal(cloud.matrix, np.identity(4))
    with WgpuRenderer() as renderer:
        # Drawn moved after being drawn where it was made, too.
        renderer.render(*_frame([_cloud(points, [[1, 0.5, 0.2, 1]], width=4)]))
        placed = renderer.render(*_frame([cloud])).pixels().astype(int)
    world = _pixels(WgpuRenderer, [twin])
    assert placed[..., :3].max() > 200
    # Placed in float32 on the GPU: a square may land a pixel off where its centre
    # falls on a pixel edge.
    assert (np.abs(placed - world).max(-1) > 0).mean() < 0.002


def test_native_nodes_take_a_transform_or_an_affine_matrix():
    cloud = native.RPointCloud(positions=np.zeros((1, 3)))
    shear = np.identity(4)
    shear[0, 1] = 0.5
    moved = cloud.with_transform(shear)
    np.testing.assert_array_equal(moved.transform, shear)
    assert moved.uid == cloud.uid
    assert moved.version("positions") == cloud.version("positions")
    for wrong in (np.ones((4, 4)), np.identity(3), np.full((4, 4), np.nan)):
        with pytest.raises(ValueError, match="affine"):
            cloud.with_transform(wrong)


def test_native_point_clouds_check_their_values():
    with pytest.raises(ValueError, match="colors"):
        native.RPointCloud(positions=np.zeros((3, 3)), colors=np.ones((2, 4)))
    with pytest.raises(ValueError, match="sizes"):
        native.RPointCloud(positions=np.zeros((3, 3)), sizes=np.float32(-1.0))
    cloud = native.RPointCloud(positions=np.zeros((3, 3)), colors=np.ones(4))
    assert cloud.colors.shape == (1, 4)
    assert cloud.version("positions") == cloud.version("colors")


def test_a_moving_point_cloud_is_drawn_where_it_is():
    cloud = _cloud([[0.0, 0, 0]], [[1, 1, 1, 1]], width=10)
    with WgpuRenderer() as renderer:
        first = renderer.render(*_frame([cloud])).pixels().astype(int)
        cloud.points = np.array([[3.0, 1.0, 0.0]])
        moved = renderer.render(*_frame([cloud])).pixels().astype(int)
    lit = lambda p: np.argwhere(p[..., :3].max(-1) > 128).mean(axis=0)  # noqa: E731
    row, column = lit(moved) - lit(first)
    # 3 right, 1 up: W / 14.2 and H / 8 pixels per unit.
    assert column == pytest.approx(3 * W / (8 * W / H), abs=2)
    assert row == pytest.approx(-H / 8, abs=2)


def test_native_point_clouds_fade_with_their_node(monkeypatch):
    # The node's alpha (a group's fade) multiplies the points' colors.
    import manim.renderer.wgpu.convert as convert

    make = convert._points_node

    def half(uid, cloud, size):
        made = make(uid, cloud, size)
        return native.RPointCloud(
            uid=uid,
            positions=made.positions,
            colors=made.colors,
            sizes=np.float32(size),
            alpha=0.5,
        )

    cloud = _cloud([[0.0, 0, 0]], [[1, 1, 1, 1]], width=10)
    full = _pixels(WgpuRenderer, [cloud])[H // 2, W // 2, :3]
    monkeypatch.setattr(convert, "_points_node", half)
    faded = _pixels(WgpuRenderer, [cloud])[H // 2, W // 2, :3]
    assert full.min() > 245
    assert 100 < faded.max() < 160  # half of white over black, in sRGB values


def test_meshes_hide_the_point_clouds_behind_them():
    sphere = Sphere(radius=1.5).shift(OUT)
    points = np.c_[np.random.default_rng(2).uniform(-3, 3, (4000, 2)), -np.ones(4000)]
    cloud = _cloud(points, [[1, 0, 0, 1]], width=4)
    pixels = _pixels(WgpuRenderer, [sphere, cloud], lights=[PointLight([0, 0, 10])])
    red = (pixels[..., 0] > 150) & (pixels[..., 1] < 80)
    assert not red[H // 2 - 20 : H // 2 + 20, W // 2 - 20 : W // 2 + 20].any()
    assert red[H // 2 - 60 : H // 2 + 60, W // 2 + 45 : W // 2 + 60].any()


def _splats(z=0.0, alpha=0.5):
    # Translucent: drawn onto the resolved layer, without MSAA.
    from manim import PointCloud

    points = np.c_[np.random.default_rng(3).uniform(-3, 3, (4000, 2)), np.full(4000, z)]
    return PointCloud(
        points, color=np.array([[1.0, 0.0, 0.0, alpha]] * 4000), size=0.15
    )


def _red(pixels):
    return (pixels[..., 0] > 100) & (pixels[..., 1] < 60) & (pixels[..., 2] < 60)


def test_meshes_hide_the_translucent_point_clouds_behind_them():
    sphere = Sphere(radius=1.5).shift(OUT)
    pixels = _pixels(
        WgpuRenderer, [sphere, _splats(-1)], lights=[PointLight([0, 0, 10])]
    )
    assert not _red(pixels)[H // 2 - 20 : H // 2 + 20, W // 2 - 20 : W // 2 + 20].any()
    assert _red(pixels)[H // 2 - 60 : H // 2 + 60, W // 2 + 45 : W // 2 + 60].any()


def test_opaque_shapes_hide_the_translucent_point_clouds_behind_them():
    # The square is in front (in 3D), though drawn first.
    square = Square(2, color=BLUE, fill_opacity=1).shift(OUT)
    camera = ThreeDCamera()
    pixels = _pixels(WgpuRenderer, [square, _splats(-1)], camera)
    centre = pixels[H // 2 - 10 : H // 2 + 10, W // 2 - 10 : W // 2 + 10]
    assert not _red(centre).any()
    assert (centre[..., 2] > 200).all()
    assert _red(pixels).mean() > 0.1  # around it


def test_translucent_point_clouds_behind_a_shape_keep_its_edges_smooth():
    # One translucent red square point over the whole frame, behind a blue
    # square drawn before it: on the square's antialiased edge, a point covers
    # only the samples the square leaves free, so the edge keeps its blue.
    from manim import PointCloud

    square = Square(3, color=ManimColor("#0000FF"), fill_opacity=1, stroke_width=0)
    square.rotate(0.3).shift(OUT)
    backdrop = PointCloud(
        np.array([[0.0, 0.0, -1.0]]),
        color=np.array([[1.0, 0.0, 0.0, 0.5]]),
        size=40.0,
        shape="square",
        max_pixels=10_000,
    )
    camera = ThreeDCamera()
    alone = _pixels(WgpuRenderer, [square], camera)[..., 2]
    covered = _pixels(WgpuRenderer, [square, backdrop], camera)
    assert covered[5, 5, 0] > 100  # the point is everywhere
    edge = (alone > 0.4 * 255) & (alone < 0.9 * 255)
    assert edge.sum() > 50
    # Blue kept: 1 - (1 - f) / 2 of it where the square covers a share f of a
    # pixel; at least 0.75 here, and half where the point covered it all.
    assert np.median(covered[..., 2][edge] / alone[edge]) > 0.75


@pytest.mark.parametrize("alpha", [1.0, 0.6])
def test_shapes_drawn_after_translucent_point_clouds_cover_them(alpha):
    from manim.renderer.opengl.renderer import OpenGLRenderer

    back = Square(4, color=YELLOW, fill_opacity=0.5).shift(2 * LEFT)
    front = Square(4, color=BLUE, fill_opacity=alpha).shift(2 * RIGHT)
    scene = [back, _splats(), front]
    wgpu, opengl = _pixels(WgpuRenderer, scene), _pixels(OpenGLRenderer, scene)
    assert _differing(wgpu, opengl, by=12) < 0.01
    covered = wgpu[H // 2 - 20 : H // 2 + 20, W * 9 // 16 : W * 11 // 16]
    if alpha == 1.0:
        assert not _red(covered).any()
    else:
        # Red points through the translucent blue: more red than the blue alone.
        assert covered[..., 0].max() > 60


def test_a_point_cloud_that_grows_is_drawn_whole():
    # More points than before: they move to a new range of the native buffers.
    first = _cloud([[0.0, 0, 0]], [[1, 1, 1, 1]], width=10)
    grown = _cloud([[x, 0.0, 0] for x in range(-3, 4)], [[1, 1, 1, 1]], width=10)
    grown.uid = first.uid
    with WgpuRenderer() as renderer:
        renderer.render(*_frame([first]))
        again = renderer.render(*_frame([grown])).pixels().astype(int)
    np.testing.assert_array_equal(again, _pixels(WgpuRenderer, [grown]))


def test_point_sizes_follow_the_frame_size():
    # The same cloud in a frame twice as large: points twice as wide, as a fresh
    # renderer draws them.
    cloud = _cloud([[0.0, 0, 0], [1.0, 0.5, 0]], [[1, 1, 1, 1]] * 2, width=6)
    camera = Camera()
    with WgpuRenderer() as renderer:
        renderer.render(*FrameBuilder(W, H).build(camera, [cloud]))
        large = renderer.render(*FrameBuilder(2 * W, 2 * H).build(camera, [cloud]))
        large = large.pixels().astype(int)
    with WgpuRenderer() as renderer:
        fresh = renderer.render(*FrameBuilder(2 * W, 2 * H).build(camera, [cloud]))
        np.testing.assert_array_equal(large, fresh.pixels().astype(int))


@pytest.mark.parametrize("three_d", [False, True], ids=["flat", "3D camera"])
def test_mobjects_fixed_in_frame_are_drawn_as_on_opengl(three_d):
    # A caption fixed in the frame over a scene whose camera moved (flat: a
    # MovingCamera zoomed and shifted; 3D: a turned ThreeDCamera): drawn where
    # the OpenGL renderer draws it, over what is behind it.
    from manim import MovingCamera, PointCloud, Text
    from manim.renderer.opengl.renderer import OpenGLRenderer

    if three_d:
        camera = ThreeDCamera()
        camera.set_phi(60 * np.pi / 180)
        camera.set_theta(-30 * np.pi / 180)
    else:
        camera = MovingCamera()
        camera.frame.scale(0.5).shift(RIGHT)
    scene = [
        Square(3, color=RED, fill_opacity=1),
        Text("caption", font_size=48).to_corner(UP + LEFT).fix_in_frame(),
        _cloud([[3.0, -2, 0]], [[1, 1, 1, 1]], width=8).fix_in_frame(),
        PointCloud(np.array([[-3.0, -2, 0]]), size=0.4).fix_in_frame(),
    ]
    wgpu = _pixels(WgpuRenderer, scene, camera)
    opengl = _pixels(OpenGLRenderer, scene, camera)
    caption = (slice(0, H // 4), slice(0, W // 3))
    assert (wgpu[caption][..., :3] > 200).all(-1).sum() > 30
    assert (np.abs(wgpu - opengl)[..., :3].max(-1) > 64).mean() < 0.01


def test_point_clouds_follow_the_camera():
    # Points keep their size in pixels: a camera that moves (here: zooms) draws
    # the unchanged cloud as a fresh renderer does.
    from manim import MovingCamera

    cloud = _cloud([[0.0, 0, 0], [1.0, 0.5, 0]], [[1, 1, 1, 1]] * 2, width=6)
    camera = MovingCamera()
    builder = FrameBuilder(W, H)
    with WgpuRenderer() as renderer:
        renderer.render(*builder.build(camera, [cloud]))
        camera.frame.scale(0.5)
        zoomed = renderer.render(*builder.build(camera, [cloud])).pixels().astype(int)
    with WgpuRenderer() as renderer:
        fresh = renderer.render(*FrameBuilder(W, H).build(camera, [cloud])).pixels()
    np.testing.assert_array_equal(zoomed, fresh.astype(int))


# -- PointCloud ------------------------------------------------------------------


def _pc_points(n=400, seed=0):
    return np.random.default_rng(seed).normal(0, 1, (n, 3)) * [1.5, 1, 0]


POINT_LOOKS = {
    "disc": {"shape": "disc", "size": 0.25},
    "square": {"shape": "square", "size": 5, "size_units": "pixels"},
    "sphere": {"shape": "sphere", "size": 0.3},
    "gaussian add": {"shape": "gaussian", "size": 0.3, "blend": "add", "opacity": 0.5},
    "outline": {
        "shape": "disc",
        "size": 0.3,
        "outline_width": 0.15,
        "outline_color": "#FFFFFF",
    },
    "glow": {"shape": "disc", "size": 0.2, "glow": 0.6, "opacity": 0.7},
}


@pytest.mark.parametrize("look", POINT_LOOKS.values(), ids=POINT_LOOKS.keys())
def test_point_cloud_looks_are_drawn_as_on_opengl(look):
    from manim import PINK, PointCloud
    from manim.renderer.opengl.renderer import OpenGLRenderer

    cloud = PointCloud(_pc_points(), color=PINK, **look)
    wgpu, opengl = _pixels(WgpuRenderer, [cloud]), _pixels(OpenGLRenderer, [cloud])
    assert (opengl[..., :3].max(-1) > 30).mean() > 0.02
    # Antialiased edges differ by a fraction of a pixel; the rest within dither.
    assert (np.abs(wgpu - opengl)[..., :3].max(-1) > 40).mean() < 0.02


def test_point_cloud_opacity_multiplies_the_color_alpha():
    from manim import PointCloud

    def centre(opacity):
        cloud = PointCloud(
            np.zeros((1, 3)),
            color=np.array([[1.0, 1.0, 1.0, 0.5]]),
            size=1.0,
            opacity=opacity,
        )
        return _pixels(WgpuRenderer, [cloud])[H // 2, W // 2, 0]

    assert centre(1.0) == pytest.approx(0.5 * 255, abs=4)
    assert centre(0.5) == pytest.approx(0.25 * 255, abs=4)
    assert centre(0.0) <= 1


def test_faint_additive_splats_add_up():
    # A thousand splats of a thousandth each make one bright one: each is a
    # quarter of an 8-bit level, which an 8-bit vector layer would round away.
    from manim import WHITE, PointCloud

    cloud = PointCloud(
        np.zeros((1000, 3)),
        color=WHITE,
        opacity=0.001,
        size=1.0,
        shape="gaussian",
        blend="add",
    )
    assert _pixels(WgpuRenderer, [cloud])[H // 2, W // 2, 0] > 200


def test_a_point_cloud_sends_its_data_once_while_it_moves_fades_and_restyles():
    from manim import PointCloud

    cloud = PointCloud(_pc_points(), values=np.arange(400.0), size=0.1)
    converter = Converter()
    first = _native_cloud(converter, _frame([cloud]), cloud.uid)
    cloud.shift(RIGHT).set_opacity(0.4).set_point_style(shape="gaussian", glow=0.3)
    cloud.shown_first, cloud.shown_count = 10, 50
    later = _native_cloud(converter, _frame([cloud]), cloud.uid)
    for field in ("positions", "colors", "sizes"):
        assert later.version(field) == first.version(field)
    assert later.shape == "gaussian"
    assert later.shown == (10, 60)
    assert later.alpha == pytest.approx(0.4)


def test_point_cloud_pixel_sizes_are_meant_at_the_reference_size():
    import dataclasses
    from contextlib import closing

    from manim import PointCloud

    cloud = PointCloud(np.zeros((1, 3)), shape="square", size_units="pixels", size=9)

    def width(size):
        nodes, config = FrameBuilder(*size).build(Camera(), [cloud])
        config = dataclasses.replace(config, reference_pixel_size=(1920, 1080))
        with closing(WgpuRenderer()) as renderer:
            lit = renderer.render(nodes, config).pixels()[..., 0] > 128
        return int(lit.any(axis=0).sum())

    assert width((1920, 1080)) == 9
    assert width((480, 270)) == 3


def test_a_point_cloud_range_draws_only_those_points():
    from manim import PointCloud

    points = np.column_stack([np.linspace(-6, 6, 13), np.zeros(13), np.zeros(13)])
    cloud = PointCloud(points, shape="square", size_units="pixels", size=4)
    cloud.shown_first, cloud.shown_count = 3, 4
    lit = _pixels(WgpuRenderer, [cloud])[..., 0] > 128
    columns = np.flatnonzero(lit.any(axis=0))
    groups = np.split(columns, np.flatnonzero(np.diff(columns) > 1) + 1)
    centres = [g.mean() for g in groups]
    expected = [W / 2 + x * W / (8 * W / H) for x in (-3, -2, -1, 0)]
    np.testing.assert_allclose(centres, expected, atol=2)


def test_point_cloud_spheres_hide_the_spheres_behind_them():
    from manim import PointCloud

    points = np.array([[0.0, 0, 1], [0.05, 0, -1]])
    colors = np.array([[1.0, 0, 0, 1], [0, 0, 1.0, 1]])
    for shape, front_shows in (("sphere", True), ("disc", False)):
        cloud = PointCloud(points, color=colors, size=0.6, shape=shape)
        centre = _pixels(WgpuRenderer, [cloud])[H // 2, W // 2, :3]
        assert (centre[0] > centre[2]) == front_shows, shape


def test_density_point_clouds_raise_on_wgpu_for_now():
    from manim import PointCloud

    with pytest.raises(CapabilityError, match="density"):
        _pixels(WgpuRenderer, [PointCloud(_pc_points(), density=True)])


def test_a_point_cloud_restyled_after_being_drawn_is_drawn_in_its_new_look():
    from manim import PINK, PointCloud

    cloud = PointCloud(_pc_points(), color=PINK, size=0.25)
    with WgpuRenderer() as renderer:
        renderer.render(*_frame([cloud]))
        # The look only (the data stays: only the look records are written).
        cloud.set_point_style(shape="gaussian", glow=0.4)
        restyled = renderer.render(*_frame([cloud])).pixels().astype(int)
    np.testing.assert_array_equal(restyled, _pixels(WgpuRenderer, [cloud]))


def test_point_cloud_scene_sizes_scale_with_the_cloud():
    from manim import PointCloud

    def width(cloud):
        lit = _pixels(WgpuRenderer, [cloud])[..., 0] > 128
        return int(lit.any(axis=0).sum())

    disc = PointCloud(np.zeros((1, 3)), shape="square", size=0.5)
    pixels = PointCloud(np.zeros((1, 3)), shape="square", size=6, size_units="pixels")
    one = width(disc)
    assert width(disc.copy().scale(2)) == pytest.approx(2 * one, abs=1)
    assert width(disc.copy().stretch(8, 0)) == pytest.approx(2 * one, abs=1)
    assert width(pixels.copy().scale(3)) == width(pixels)


def test_unknown_paints_and_materials_raise_on_wgpu():
    # Paints and materials of one's own that the renderer does not know are not
    # drawn as something else.
    from dataclasses import dataclass

    from manim import Sphere
    from manim.appearance.material import Material
    from manim.appearance.paint import Paint
    from manim.renderer.protocol import CapabilityError

    class Opaque(Paint):
        __slots__ = ("_rgbas",)

        @property
        def rgbas(self):
            return self._rgbas

        def __init__(self):
            object.__setattr__(self, "_rgbas", np.ones((1, 4)))

        def resolve(self, points):
            return ("my", "paint")

    @dataclass(frozen=True, slots=True)
    class Toon(Material):
        bands: int = 3

    for mobject in (
        Square(fill_opacity=1).set_fill(Opaque()),
        Square(fill_opacity=1).set_material(Toon()),
        Sphere(material=Toon()),
    ):
        with pytest.raises(CapabilityError):
            _pixels(WgpuRenderer, [mobject], lights=[PointLight([0, 0, 10])])


def test_what_the_native_scene_cannot_draw_raises_a_capability_error():
    # A 3D shape inside a clipping group's mask is unsupported in Rust
    # (Error::Unsupported); Python sees the protocol's CapabilityError.
    from manim.renderer.wgpu.convert import NativeOptions, native_config

    triangle = native.MeshData(
        np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]),
        np.array([0, 1, 2], dtype=np.uint32),
        np.array([[0.0, 0, 1]] * 3),
    )
    clip = native.RClippingGroup(
        mask=native.RShape3D(mesh=triangle), content=native.RGroup(children=[])
    )
    _, config = _frame([])
    with WgpuRenderer() as renderer:
        renderer.render(*_frame([]))
        with pytest.raises(CapabilityError, match="mask"):
            renderer._native.render(
                native.RGroup(children=[clip]),
                native_config(config, NativeOptions(), {}),
                None,
            )


def test_a_lit_gradient_is_lit_stop_by_stop_as_on_the_other_renderers():
    # The other renderers light every stop of a lit gradient (review of #5178);
    # the wgpu renderer draws the same stops.
    from manim import PURE_BLUE, PURE_RED, PbrMaterial

    def square():
        return (
            Square(3, fill_opacity=1, stroke_width=0)
            .set_fill([PURE_RED, PURE_BLUE])
            .set_material(PbrMaterial())
        )

    # Dim enough that neither stop saturates to white.
    lights = [PointLight([0, 0, 10], intensity=60)]
    wgpu = _pixels(WgpuRenderer, [square()], lights=lights)
    cairo = _pixels(CairoRenderer, [square()], lights=lights)
    # Inside the square, away from its antialiased edges: the gradient runs
    # from corner to corner, so its colors differ across the square.
    inside = (slice(H // 2 - 8, H // 2 + 8), slice(W // 2 - 8, W // 2 + 8))
    drawn = wgpu[inside][..., :3]
    assert len({tuple(rgb) for rgb in drawn.reshape(-1, 3)}) > 10
    assert np.abs(drawn - cairo[inside][..., :3]).max() <= 8


def test_packets_carry_the_effects():
    from manim.renderer.wgpu.effects import Bloom, ShaderEffect

    vignette = ShaderEffect(
        """
        fn effect(uv: vec2<f32>, pixel: vec2<i32>) -> vec4<f32> {
            let color = textureLoad(source, pixel, 0);
            let fade = 1.0 - value(0u) * dot(uv - 0.5, uv - 0.5);
            return vec4<f32>(color.rgb * fade, color.a);
        }
        """,
        values=(1.5,),
    )
    options = NativeOptions(effects=(Bloom(threshold=0.5, intensity=1.0), vignette))
    objects = _glowing_sphere(options)
    packets = _glowing_sphere(options, "packets")
    assert not np.array_equal(objects, _glowing_sphere(NativeOptions(), "packets"))
    assert np.abs(objects - packets).max() <= 1


def test_a_packet_with_a_bad_effect_is_refused():
    import struct

    from manim.renderer.wgpu import wire
    from manim.renderer.wgpu.convert import Converter, native_config

    converter = Converter(wire)
    nodes, config = _frame([Square()])
    root, shapes = converter.root(nodes, config)
    good = wire.PacketWriter().packet(
        root, native_config(config, NativeOptions(), shapes)
    )
    # Without effects, a FRAME ends with an effects count of 0; here one
    # effect of an unknown kind (7) follows it.
    bad = _with_frame_tail(good, struct.pack("<IIII", 1, 0, 7, 0))
    with pytest.raises(ValueError, match="unknown effect kind 7"):
        native.WgpuRenderer().render_packet(bad)


def _last_op(packet):
    import struct

    offset, last = 8, 8
    while offset < len(packet):
        last = offset
        offset += 8 + struct.unpack_from("<HHI", packet, offset)[2]
    return last


def _with_frame_tail(packet, tail):
    """``packet`` with its FRAME's effects (the last 8 bytes) replaced by ``tail``."""
    import struct

    start = _last_op(packet)
    tag, _, length = struct.unpack_from("<HHI", packet, start)
    body = packet[start + 8 : start + 8 + length][:-8] + tail
    return packet[:start] + struct.pack("<HHI", tag, 0, len(body)) + body
