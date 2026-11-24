// Vector pipeline: fills and strokes of every Shape2D in the scene.
//
// All geometry lives in a few large storage buffers that are shared by every
// object ("vertex pulling"). The CPU encodes one indirect draw per fill and
// per stroke, and the whole opaque or transparent pass is a single
// multi_draw_indirect call. Each draw's `first_instance` points into the
// `instances` table, which tells this shader what to generate:
//
//   fill   draw: instance_count = 1, vertex_index walks the object's
//                pre-tessellated triangles in `fill_vertices`.
//   stroke draw: instance_count = number of curves, one instance per cubic
//                curve; vertex_index enumerates procedurally generated
//                ribbon / joint / cap triangles (see `stroke_vertex`).
//   points draw: instance_count = 1, six vertices per point of a point
//                cloud, whose points sit in `stroke_points` (see
//                `point_vertex`).
//
// Depth ordering of flat 2D shapes: every object gets a `layer` from its
// painter's order. The fragment shader pulls the depth slightly towards the
// camera per layer, so later objects win the depth test against earlier,
// coplanar ones. This reproduces Manim's painter's order while keeping real
// 3D depth (see `layered_depth`).
//
// That bias only orders vector shapes among themselves: they have their own
// depth buffer. Occlusion by meshes is a separate, unbiased test against the
// G-buffer depth (`hidden_by_meshes`). Otherwise a late shape with a large
// layer could be pulled in front of a mesh surface it is behind.
//
// Clipping: each ClippingGroup's mask is first rendered with this same
// shader (entry point `fs_mask`) into one layer of `mask_layers`. Content
// inside the group reads its layer at its own pixel and multiplies its
// alpha by the mask's alpha. Masks of nested groups are themselves clipped
// by the enclosing mask, so one lookup covers all enclosing groups.
//
// Camera views: the fill of a CameraView shape is the picture of another
// camera, rendered before the frame into one layer of `camera_views`
// (linear, premultiplied, see composite.wgsl). The fill color tints it.
//
// Images: a fill may show an image (Shape2D.fill_image), one layer of
// `images` (sRGB values premultiplied by alpha, with mip levels). Images of
// different sizes share the layer size: each sits in the top left corner of
// its layer, its edge pixels repeated into the rest (so lower mip levels do
// not bleed), and `image_regions` says where. `Object.view` tells them
// apart: camera view layers are 0 and up, NO_VIEW is -1, image layer i is
// -2 - i.

// ---------------------------------------------------------------------------
// Bindings (layouts mirror the record structs in native/src/render/packet/records.rs)
// ---------------------------------------------------------------------------

#include "frame.wgsl"
#include "color.wgsl"

const NO_CLIP: i32 = -1;

struct Object {
    model: mat4x4<f32>,
    layer: f32,                 // fill layer; the stroke uses layer + 1
    clip: i32,                  // layer in `mask_layers`, or NO_CLIP
    flags: u32,                 // FLAG_* bits
    fill_colors: u32,           // index of the shape's first point in `fill_colors`
    alpha: f32,                 // Node.alpha times every one above: multiplies every color's alpha
    view: i32,                  // layer in `camera_views` shown by the fill, or NO_VIEW
    view_scale: vec2<f32>,      // 1 / (width, height) of a camera view's plane
};

const NO_VIEW: i32 = -1;

/// The stroke ribbon faces the camera (Curve3D) instead of lying in the
/// object's XY plane (Shape2D).
const FLAG_CAMERA_FACING: u32 = 1u;

/// Draw the object only while its local +z axis faces the camera (masks of
/// one-sided clipping groups, e.g. the faces of a portal cube).
const FLAG_FRONT_ONLY: u32 = 2u;

const KIND_FILL: u32 = 0u;
const KIND_STROKE: u32 = 1u;
const KIND_POINTS: u32 = 2u;

struct Instance {
    kind: u32,
    object: u32,
    curve: u32,                 // stroke: index into `stroke_curves`; points: the first point
    _pad: u32,
};

// Geometry only: the color comes from the shape's per-point fill colors,
// so a triangulation stays valid while colors and opacity animate.
struct FillVertex {
    position: vec2<f32>,        // local 2D
    curve: u32,                 // source cubic, relative to the shape
    t: f32,                     // parameter on the source cubic
};

// Also a point of a point cloud: `width` is then its size in pixels.
struct StrokePoint {
    position: vec3<f32>,        // local; z = 0 for Shape2D
    width: f32,                 // full stroke width in world units
    color: vec4<f32>,
};

const NO_NEIGHBOR: i32 = -1;

struct StrokeCurve {
    first_point: u32,           // index of the curve's 4 control points
    prev_point: i32,            // first point of the previous curve, or NO_NEIGHBOR
    next_point: i32,            // first point of the next curve, or NO_NEIGHBOR
    start_joint: u32,           // JointType shared with the previous curve
    end_joint: u32,             // JointType shared with the next curve
    start_cap: u32,             // CapStyle, used when there is no previous curve
    end_cap: u32,               // CapStyle, used when there is no next curve
    _pad: u32,
};

@group(0) @binding(1) var<storage, read> objects: array<Object>;
@group(0) @binding(2) var<storage, read> instances: array<Instance>;
@group(0) @binding(3) var<storage, read> fill_vertices: array<FillVertex>;
@group(0) @binding(4) var<storage, read> fill_colors: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> stroke_points: array<StrokePoint>;
@group(0) @binding(6) var<storage, read> stroke_curves: array<StrokeCurve>;
@group(0) @binding(7) var mask_layers: texture_2d_array<f32>;
@group(0) @binding(8) var mesh_depth: texture_depth_multisampled_2d;
@group(0) @binding(9) var camera_views: texture_2d_array<f32>;
@group(0) @binding(10) var camera_view_sampler: sampler;
@group(0) @binding(11) var images: texture_2d_array<f32>;
@group(0) @binding(12) var image_sampler: sampler;
// Per image layer: the center of the image's region (uv) and its size.
@group(0) @binding(13) var<storage, read> image_regions: array<vec4<f32>>;

// ---------------------------------------------------------------------------
// Shared vertex output
// ---------------------------------------------------------------------------

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(3) @interpolate(flat) layer: f32,
    @location(4) @interpolate(flat) clip: i32,
    // 1 / clip w, linear in screen space: see layer_slope().
    @location(5) @interpolate(linear) inverse_w: f32,
    // Camera views: the layer (NO_VIEW for everything else) and where in
    // the picture this fragment is.
    @location(6) @interpolate(flat) view: i32,
    @location(7) picture: vec2<f32>,
    // Strokes: where across the ribbon this fragment is, in half widths
    // (-1 and +1 on its edges, see stroke_coverage), or how far from the
    // center of a joint or cap; 0 everywhere else.
    @location(8) edge: f32,
};

fn project(world: vec3<f32>) -> vec4<f32> {
    return frame.view_projection * vec4<f32>(world, 1.0);
}

/// How far one layer is pulled towards the camera, as a fraction of the
/// depth change across one pixel.
const LAYER_SLOPE_SCALE: f32 = 1.0 / 64.0;

/// Depth of a fragment on layer `layer`.
///
/// A constant offset per layer is enough for surfaces facing the camera. On
/// a steeply tilted plane the rasterizer's sub-pixel snapping moves the
/// interpolated depth by more than that, and coplanar layers z-fight. Adding
/// a fraction of the depth slope (like a slope-scaled polygon offset) keeps
/// the layers apart at any angle.
fn layered_depth(depth: f32, layer: f32, slope: f32) -> f32 {
    return depth - layer * (frame.layer_depth_step + LAYER_SLOPE_SCALE * slope);
}

/// The depth change across one pixel, for the layer bias.
///
/// The bias multiplies the slope by the layer, so the slope's error is
/// multiplied too, and it must stay below one layer step even for layers
/// in the hundreds (every object of a scene, meshes included, takes a
/// painter's order). `fwidth` of the depth itself is too coarse for that
/// under a perspective projection: far from the camera the depth is close
/// to 1, where float32 resolves only about 6e-8, so the difference between
/// neighbouring pixels comes out with an error of that size, and coplanar
/// layers in the hundreds swap. In perspective the depth is
/// `z = -P[2][2] + P[2][3] / w`, so its slope is `|P[2][3]|` times the slope
/// of `1 / w`, which is far from 1 and resolved a thousand times finer.
/// Orthographic depth is linear in the view depth and keeps `fwidth(z)`.
fn layer_slope(in: VertexOutput) -> f32 {
    let perspective = frame.projection[2][3] != 0.0;  // row 3 (w) reads view z
    return select(fwidth(in.clip_position.z), abs(frame.projection[3][2]) * fwidth(in.inverse_w), perspective);
}

/// A position outside the clip volume; triangles made of it are discarded.
const CULLED = vec4<f32>(0.0, 0.0, 2.0, 1.0);

@vertex
fn vs_main(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> VertexOutput {
    let instance = instances[instance_index];
    let object = objects[instance.object];
    if (object.flags & FLAG_FRONT_ONLY) != 0u && !faces_camera(object) {
        var culled: VertexOutput;
        culled.clip_position = CULLED;
        culled.view = NO_VIEW;
        return culled;
    }
    var out: VertexOutput;
    if instance.kind == KIND_FILL {
        out = fill_vertex(object, vertex_index);
    } else if instance.kind == KIND_POINTS {
        out = point_vertex(object, instance.curve, vertex_index);
    } else {
        out = stroke_vertex(object, stroke_curves[instance.curve], vertex_index);
    }
    out.inverse_w = 1.0 / out.clip_position.w;
    return out;
}

struct FragmentOutput {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

/// Vector layer passes: premultiplied color plus the layered depth.
///
/// The vector layer starts out transparent and is composited over the lit
/// 3D layer later, so colors are premultiplied by alpha: that makes MSAA
/// resolve and "over" blending exact for partially covered pixels.
/// Whether the object's plane shows its front (+z) side to the camera. A
/// plane faces the camera either everywhere or nowhere, so testing its
/// origin decides for the whole object.
fn faces_camera(object: Object) -> bool {
    let x_axis = (object.model * vec4<f32>(1.0, 0.0, 0.0, 0.0)).xyz;
    let y_axis = (object.model * vec4<f32>(0.0, 1.0, 0.0, 0.0)).xyz;
    let origin = (object.model * vec4<f32>(0.0, 0.0, 0.0, 1.0)).xyz;
    return dot(cross(x_axis, y_axis), towards_camera(origin)) > 0.0;
}

// Frames with meshes: each sample is tested against the meshes' depth at
// that sample, so reading `sample_index` shades every sample on its own
// (with 4 MSAA samples, four times the work of `fs_flat`).
@fragment
fn fs_main(in: VertexOutput, @builtin(sample_index) sample: u32) -> FragmentOutput {
    // Derivatives must be taken before any fragment may be discarded.
    // The mesh test compares against a stored depth, which is as coarse as
    // `fwidth(z)`; the layer bias needs the finer slope (see layer_slope).
    let slope = fwidth(in.clip_position.z);
    let fine_slope = layer_slope(in);
    let gradients = picture_gradients(in);
    let coverage = stroke_coverage(in.edge, fwidth(in.edge));
    if hidden_by_meshes(in.clip_position, sample, slope) {
        discard;
    }
    return layered_fragment(in, coverage, gradients, fine_slope);
}

// Frames without meshes: nothing to hide shapes, so one shading per pixel,
// written to the samples it covers.
@fragment
fn fs_flat(in: VertexOutput) -> FragmentOutput {
    let fine_slope = layer_slope(in);
    let gradients = picture_gradients(in);
    let coverage = stroke_coverage(in.edge, fwidth(in.edge));
    return layered_fragment(in, coverage, gradients, fine_slope);
}

fn layered_fragment(in: VertexOutput, coverage: f32, gradients: vec4<f32>, fine_slope: f32) -> FragmentOutput {
    var covered = in;
    covered.color.a *= coverage;
    var out: FragmentOutput;
    out.color = premultiplied(shade(covered, gradients));
    out.depth = layered_depth(in.clip_position.z, in.layer, fine_slope);
    return out;
}

/// How much of this pixel a stroke's ribbon covers, from `edge` (in half
/// widths across the ribbon, ±1 on its edges) and how much it changes per
/// pixel: the distance to the nearer edge in pixels, plus one half for the
/// pixel's own half width (a box filter, as Cairo's coverage), and at most
/// the stroke's width in pixels, so lines thinner than a pixel fade instead
/// of covering it. 1 off strokes, where `edge` does not change.
fn stroke_coverage(edge: f32, per_pixel: f32) -> f32 {
    if per_pixel <= 0.0 {
        return 1.0;
    }
    let half_width = 1.0 / per_pixel;
    return clamp(min((1.0 - abs(edge)) * half_width + 0.5, 2.0 * half_width), 0.0, 1.0);
}

/// Whether a mesh is in front of this sample. Shapes lying on a mesh surface
/// stay visible, since vector shapes are drawn on top of meshes in painter's
/// order. Coplanar surfaces rasterized from different triangles differ by
/// the rasterizer's sub-pixel snapping, about 1/256 of a pixel's depth
/// change, so the tolerance is a small fraction of it: a larger one would
/// let shapes just behind a surface show through at grazing angles, where
/// a pixel spans a long depth range.
const MESH_DEPTH_TOLERANCE: f32 = 1.0 / 32.0;

fn hidden_by_meshes(position: vec4<f32>, sample: u32, slope: f32) -> bool {
    let mesh = textureLoad(mesh_depth, vec2<i32>(floor(position.xy)), i32(sample));
    return position.z > mesh + MESH_DEPTH_TOLERANCE * slope + 1e-7;
}

/// Mask passes render without a depth buffer: color (alpha) only.
@fragment
fn fs_mask(in: VertexOutput) -> @location(0) vec4<f32> {
    let gradients = picture_gradients(in);
    var covered = in;
    covered.color.a *= stroke_coverage(in.edge, fwidth(in.edge));
    return premultiplied(shade(covered, gradients));
}

/// How `in.picture` changes per pixel across and down (for the mip level
/// of images): taken while every fragment of the quad is still running.
fn picture_gradients(in: VertexOutput) -> vec4<f32> {
    return vec4<f32>(dpdx(in.picture), dpdy(in.picture));
}

/// A straight-alpha color times the object's alpha (fades).
fn faded(color: vec4<f32>, object: Object) -> vec4<f32> {
    return vec4<f32>(color.rgb, min(color.a * object.alpha, 1.0));
}

fn premultiplied(color: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(color.rgb * color.a, color.a);
}

fn shade(in: VertexOutput, gradients: vec4<f32>) -> vec4<f32> {
    var color = in.color;
    if in.view >= 0 {
        color = tinted_picture(color, in);
    } else if in.view < NO_VIEW {
        color = tinted_image(color, in, gradients);
    }
    if in.clip != NO_CLIP {
        let pixel = vec2<i32>(floor(in.clip_position.xy));
        color.a *= textureLoad(mask_layers, pixel, in.clip, 0).a;
    }
    // Fully masked fragments must not write depth and hide what is behind.
    if color.a <= 0.0 {
        discard;
    }
    return color;
}

/// A camera view's picture at this fragment, tinted by the fill color.
/// The picture is linear and premultiplied; vector colors are sRGB values
/// with straight alpha.
fn tinted_picture(tint: vec4<f32>, in: VertexOutput) -> vec4<f32> {
    let picture = textureSampleLevel(camera_views, camera_view_sampler, in.picture, in.view, 0.0);
    if picture.a <= 0.0 {
        return vec4<f32>(0.0);
    }
    let srgb = linear_to_srgb(picture.rgb / picture.a);
    return vec4<f32>(srgb * tint.rgb, picture.a * tint.a);
}

/// An image at this fragment, tinted by the fill color. Both are sRGB
/// values; the image is stored premultiplied, so filtering does not darken
/// its transparent edges.
fn tinted_image(tint: vec4<f32>, in: VertexOutput, gradients: vec4<f32>) -> vec4<f32> {
    let layer = NO_VIEW - 1 - in.view;
    let region = image_regions[layer];
    let size = region.zw;
    let uv = region.xy + (in.picture - vec2<f32>(0.5)) * size;
    let image = textureSampleGrad(images, image_sampler, uv, layer, gradients.xy * size, gradients.zw * size);
    if image.a <= 0.0 {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(image.rgb / image.a * tint.rgb, image.a * tint.a);
}

// ---------------------------------------------------------------------------
// Fill: pre-tessellated triangles (see native/src/render/pack/shapes/tessellation.rs)
// ---------------------------------------------------------------------------

/// The fill color at a vertex: the cubic Bezier of its source curve's four
/// point colors at the vertex's parameter t.
fn fill_color(object: Object, vertex: FillVertex) -> vec4<f32> {
    let first = object.fill_colors + vertex.curve * 4u;
    let s = 1.0 - vertex.t;
    let t = vertex.t;
    return s * s * s * fill_colors[first]
        + 3.0 * s * s * t * fill_colors[first + 1u]
        + 3.0 * s * t * t * fill_colors[first + 2u]
        + t * t * t * fill_colors[first + 3u];
}

fn fill_vertex(object: Object, vertex_index: u32) -> VertexOutput {
    let vertex = fill_vertices[vertex_index];
    let world = (object.model * vec4<f32>(vertex.position, 0.0, 1.0)).xyz;

    var out: VertexOutput;
    out.clip_position = project(world);
    out.layer = object.layer;
    out.clip = object.clip;
    out.color = faded(fill_color(object, vertex), object);
    out.view = object.view;
    // The plane is centered on the local origin; texture rows go down.
    out.picture = vec2<f32>(0.5, 0.5) + vec2<f32>(1.0, -1.0) * vertex.position * object.view_scale;
    return out;
}

// ---------------------------------------------------------------------------
// Points: a square of whole pixels per point of a point cloud, as OpenGL
// draws points (gl_PointSize): `width` pixels wide at any distance, and
// placed so that its edges fall on pixel edges, which makes it cover
// exactly the pixels whose centers are inside it.
// ---------------------------------------------------------------------------

/// Corners of the two triangles of a point's square, in half sizes.
const POINT_CORNERS = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0),
);

/// A point of a clipped cloud (the general pipeline, for its mask lookup):
/// a square of the point's size in pixels, whatever its look (clipped clouds
/// are rare; their shapes are drawn by the lean pipeline only).
fn point_vertex(object: Object, first_point: u32, vertex_index: u32) -> VertexOutput {
    let look = point_look(first_point);
    var point = stroke_points[first_point + 2u + vertex_index / 6u];
    if look.in_pixels {
        point.width = max(1.0, floor(1.0 + (point.width - 1.0) * look.pixel_scale));
    } else {
        let at = project((object.model * vec4<f32>(point.position, 1.0)).xyz);
        point.width = max(1.0, floor(point.width / (2.0 * at.w * frame.viewport.w / frame.projection[1][1])));
    }
    var out: VertexOutput;
    out.view = NO_VIEW;
    out.picture = vec2<f32>(0.0);
    out.layer = object.layer;
    out.clip = object.clip;
    out.edge = 0.0;
    out.color = faded(point.color, object);
    let center = project((object.model * vec4<f32>(point.position, 1.0)).xyz);
    if center.w <= 0.0 {
        out.clip_position = CULLED;
        return out;
    }
    // In pixels from the frame's lower left corner (the square is
    // symmetric, so which way rows count does not matter).
    let size = frame.viewport.xy;
    let pixel = (center.xy / center.w * 0.5 + 0.5) * size;
    let half = 0.5 * point.width;
    let snapped = round(pixel - half) + half;
    let corner = snapped + POINT_CORNERS[vertex_index % 6u] * half;
    let ndc = corner / size * 2.0 - 1.0;
    out.clip_position = vec4<f32>(ndc * center.w, center.z, center.w);
    return out;
}

// The lean point pipeline: unclipped point clouds, which need none of the
// general pipeline's per-fragment work. A point is a quad facing the
// camera, so its depth is the same at every corner and the layer bias is a
// constant: set in the vertex shader, which keeps the depth test early (no
// frag_depth). The cloud's look comes first in its point records (two
// records, see pack/vectors.rs `look_records`), its points after.

struct PointLook {
    shape: u32,                 // 0 disc, 1 square, 2 sphere, 3 gaussian
    in_pixels: bool,            // sizes in pixels at the reference size
    pixel_scale: f32,           // the frame's size over the reference size
    min_pixels: f32,
    max_pixels: f32,
    outline_width: f32,         // fraction of the diameter
    glow: f32,                  // halo reach, fraction of the diameter
    blend: u32,                 // 0 over, 1 add, 2 max
    outline_color: vec4<f32>,
};

fn point_look(first: u32) -> PointLook {
    let a = stroke_points[first];
    let b = stroke_points[first + 1u];
    var look: PointLook;
    look.shape = u32(a.position.x);
    look.in_pixels = a.position.y > 0.5;
    look.pixel_scale = a.position.z;
    look.min_pixels = a.width;
    look.max_pixels = a.color.x;
    look.outline_width = a.color.y;
    look.glow = a.color.z;
    look.blend = u32(a.color.w);
    look.outline_color = b.color;
    return look;
}

const SHAPE_SQUARE: u32 = 1u;
const SHAPE_SPHERE: u32 = 2u;
const SHAPE_GAUSSIAN: u32 = 3u;
const BLEND_OVER: u32 = 0u;

struct PointOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) @interpolate(flat) color: vec4<f32>,
    // Across the point, -1..1 at its edge (more with a glow or a splat).
    @location(1) uv: vec2<f32>,
    // shape, diameter in pixels, outline width, glow
    @location(2) @interpolate(flat) look: vec4<f32>,
    @location(3) @interpolate(flat) outline: vec4<f32>,
    @location(4) @interpolate(flat) blend: u32,
};

@vertex
fn vs_points(
    @builtin(vertex_index) vertex_index: u32,
    @builtin(instance_index) instance_index: u32,
) -> PointOutput {
    let instance = instances[instance_index];
    let object = objects[instance.object];
    let look = point_look(instance.curve);
    let point = stroke_points[instance.curve + 2u + vertex_index / 6u];
    var out: PointOutput;
    out.color = faded(point.color, object);
    out.blend = look.blend;
    let center = project((object.model * vec4<f32>(point.position, 1.0)).xyz);
    if center.w <= 0.0 || out.color.a <= 0.0 {
        out.clip_position = CULLED;
        return out;
    }
    let size = frame.viewport.xy;
    var pixels: f32;
    if look.in_pixels {
        pixels = 1.0 + (point.width - 1.0) * look.pixel_scale;
    } else {
        // A diameter in the cloud's units (scaled with it, as manim's
        // size_scale: the cube root of the volume its matrix scales by), at
        // the point's depth, as pixel_size() does.
        let linear = mat3x3<f32>(object.model[0].xyz, object.model[1].xyz, object.model[2].xyz);
        var scale = pow(abs(determinant(linear)), 1.0 / 3.0);
        if scale < 1e-4 {
            scale = max(length(linear[0]), max(length(linear[1]), length(linear[2])));
        }
        pixels = point.width * scale / (2.0 * center.w * frame.viewport.w / frame.projection[1][1]);
    }
    pixels = clamp(pixels, look.min_pixels, look.max_pixels);
    var pixel = (center.xy / center.w * 0.5 + 0.5) * size;
    var reach: f32;
    if look.shape == SHAPE_SQUARE {
        pixels = max(1.0, floor(pixels));
        pixel = round(pixel - 0.5 * pixels) + 0.5 * pixels;
        reach = 0.5 * pixels;
    } else {
        // Half a pixel more for the antialiased edge (the coverage ramp is one
        // pixel wide, centred on the edge); splats and glows reach further. The
        // quad is no larger than it must be: small points are most of a
        // cloud's cost, and their quads are mostly margin.
        var pad = 2.0 * look.glow;
        if look.shape == SHAPE_GAUSSIAN {
            pad += 0.6;
        }
        reach = 0.5 * pixels * (1.0 + pad) + 0.5;
    }
    let corner = POINT_CORNERS[vertex_index % 6u];
    let depth = layered_depth(center.z / center.w, object.layer, 0.0);
    out.clip_position = vec4<f32>((pixel + corner * reach) / size * 2.0 - 1.0, depth, 1.0);
    out.uv = corner * reach / (0.5 * pixels);
    out.look = vec4<f32>(f32(look.shape), pixels, look.outline_width, look.glow);
    out.outline = look.outline_color;
    return out;
}

/// The point's straight-alpha color at this fragment, as its look says
/// (the same shapes as the OpenGL point_sprite shader).
fn point_color(in: PointOutput) -> vec4<f32> {
    let shape = u32(in.look.x);
    let r = length(in.uv);
    let aa = 2.0 / max(in.look.y, 1e-3);
    var color = in.color;
    var coverage = 1.0;
    if shape == SHAPE_GAUSSIAN {
        coverage = exp(-2.0 * r * r);
    } else if shape != SHAPE_SQUARE {
        coverage = clamp((1.0 - r) / aa + 0.5, 0.0, 1.0);
        if shape == SHAPE_SPHERE && r < 1.0 {
            let n = vec3<f32>(in.uv, sqrt(max(0.0, 1.0 - r * r)));
            let l = normalize(vec3<f32>(-0.5, 0.6, 0.8));
            let diffuse = max(dot(n, l), 0.0);
            let spec = pow(max(dot(reflect(-l, n), vec3<f32>(0.0, 0.0, 1.0)), 0.0), 24.0);
            color = vec4<f32>(color.rgb * (0.25 + 0.75 * diffuse) + vec3<f32>(0.35 * spec), color.a);
        }
        if in.look.z > 0.0 {
            let inner = 1.0 - 2.0 * in.look.z;
            let ring = clamp((r - inner) / aa + 0.5, 0.0, 1.0);
            color = mix(color, in.outline, ring);
        }
    }
    var alpha = color.a * coverage;
    let glow = in.look.w;
    if glow > 0.0 && (shape == 0u || shape == SHAPE_SPHERE) {
        let halo = exp(-3.0 * pow(max(r - 1.0, 0.0) / (2.0 * glow), 2.0));
        let outside = 1.0 - coverage;
        color = vec4<f32>(mix(color.rgb, in.color.rgb, outside), color.a);
        alpha += in.color.a * 0.55 * halo * outside;
    }
    return vec4<f32>(color.rgb, alpha);
}

fn point_fragment(in: PointOutput) -> vec4<f32> {
    let color = point_color(in);
    // Only what adds nothing even in sums: the vector layer is half floats,
    // so thousands of faint splats of an additive cloud add up.
    if color.a <= 1.0 / 16384.0 {
        discard;
    }
    // Premultiplied: "over" blends with it as the vector layer does, "add"
    // and "max" add or compare premultiplied colors.
    return premultiplied(vec4<f32>(color.rgb, min(color.a, 1.0)));
}

@fragment
fn fs_points(in: PointOutput) -> @location(0) vec4<f32> {
    return point_fragment(in);
}

// Over meshes: each sample is tested against the meshes' depth, as fs_main
// does for shapes.
@fragment
fn fs_points_over_meshes(in: PointOutput, @builtin(sample_index) sample: u32) -> @location(0) vec4<f32> {
    if hidden_by_meshes(in.clip_position, sample, 0.0) {
        discard;
    }
    return point_fragment(in);
}

// Translucent clouds that write no depth are drawn without MSAA, onto the
// resolved vector layer (passes/vector.rs): their splats are smooth already,
// and blending them into every sample of a multisampled target costs most of
// a dense cloud's frame. In place of the depth test, a point counts the
// samples where nothing drawn before it (meshes, shapes) is in front, and
// covers that share of the pixel, so its edges against shapes and meshes
// stay as smooth as with MSAA.

/// Samples per pixel of the depth buffers tested.
override RESOLVED_SAMPLES: i32 = 4;
/// Whether to test the vector layer's depth (something was drawn before).
override TEST_SHAPES: bool = false;
/// Whether to test the meshes' depth.
override TEST_MESHES: bool = false;

@group(1) @binding(0) var shape_depth: texture_depth_multisampled_2d;

/// The share of the pixel's samples where the point is in front.
fn resolved_coverage(position: vec4<f32>) -> f32 {
    let pixel = vec2<i32>(floor(position.xy));
    var shown = 0;
    for (var index = 0; index < RESOLVED_SAMPLES; index++) {
        var hidden = false;
        if TEST_MESHES {
            hidden = position.z > textureLoad(mesh_depth, pixel, index) + 1e-7;
        }
        if TEST_SHAPES {
            hidden = hidden || position.z > textureLoad(shape_depth, pixel, index);
        }
        shown += select(1, 0, hidden);
    }
    return f32(shown) / f32(RESOLVED_SAMPLES);
}

@fragment
fn fs_points_resolved(in: PointOutput) -> @location(0) vec4<f32> {
    var coverage = 1.0;
    if TEST_SHAPES || TEST_MESHES {
        coverage = resolved_coverage(in.clip_position);
        if coverage <= 0.0 {
            discard;
        }
    }
    return point_fragment(in) * coverage;
}

// ---------------------------------------------------------------------------
// Stroke: one instance per cubic curve, expanded into a flat ribbon. Widths
// are in world units and ignore the object's scale, like Manim's stroke
// widths.
//
// The ribbon is built around a "ribbon normal" n: its edges are offset along
// cross(n, tangent), and joint and cap fans rotate around n.
//
//   Shape2D: n is the shape's plane normal, so the ribbon lies in the plane.
//   Curve3D: n points from the curve towards the camera at every point, so
//            the ribbon always faces the viewer. Being in world units, it
//            gets thinner with distance under a perspective camera.
//
// Neighbouring curves evaluate n at their shared anchor, so they agree on
// the joint geometry.
//
// Vertex index layout of one curve instance:
//
//   [0, RIBBON)                 ribbon: SEGMENTS quads along the curve
//   [RIBBON, RIBBON + FAN_V)    start cap (only if there is no previous curve)
//   [RIBBON + FAN_V, END)       end joint with the next curve, or end cap
//
// Unused triangles are collapsed to CULLED.
// ---------------------------------------------------------------------------

const SEGMENTS: u32 = 24u;
const FAN_TRIANGLES: u32 = 8u;
const RIBBON_VERTICES: u32 = SEGMENTS * 6u;
const FAN_VERTICES: u32 = FAN_TRIANGLES * 3u;
// Keep in sync with STROKE_VERTEX_COUNT in native/src/render/packet/records.rs.
const STROKE_VERTEX_COUNT: u32 = RIBBON_VERTICES + 2u * FAN_VERTICES;

// Values of manim's LineJointType / CapStyleType.
const JOINT_AUTO: u32 = 0u;
const JOINT_ROUND: u32 = 1u;
const JOINT_BEVEL: u32 = 2u;
const JOINT_MITER: u32 = 3u;
const CAP_ROUND: u32 = 1u;
const CAP_SQUARE: u32 = 3u;

/// Miters longer than this many half widths fall back to a bevel (Cairo's
/// default miter limit is 10).
const MITER_LIMIT: f32 = 10.0;
const PI: f32 = 3.14159265358979;

/// A cubic curve in world space with its per-control-point style.
struct Curve {
    p: array<vec3<f32>, 4>,
    width: vec4<f32>,
    color: array<vec4<f32>, 4>,
    normal: vec3<f32>,          // ribbon normal, see `oriented`
    facing: bool,               // FLAG_CAMERA_FACING
};

fn load_curve(object: Object, first_point: u32) -> Curve {
    var curve: Curve;
    for (var i = 0u; i < 4u; i++) {
        let point = stroke_points[first_point + i];
        curve.p[i] = (object.model * vec4<f32>(point.position, 1.0)).xyz;
        curve.width[i] = point.width;
        curve.color[i] = point.color;
    }
    let x_axis = (object.model * vec4<f32>(1.0, 0.0, 0.0, 0.0)).xyz;
    let y_axis = (object.model * vec4<f32>(0.0, 1.0, 0.0, 0.0)).xyz;
    curve.normal = normalize(cross(x_axis, y_axis));
    curve.facing = (object.flags & FLAG_CAMERA_FACING) != 0u;
    return curve;
}

/// The curve with its ribbon normal set for a ribbon vertex at `point`.
fn oriented(curve: Curve, point: vec3<f32>) -> Curve {
    var result = curve;
    if curve.facing {
        result.normal = towards_camera(point);
    }
    return result;
}

/// Unit vector from `point` towards the viewer.
fn towards_camera(point: vec3<f32>) -> vec3<f32> {
    // Orthographic projections keep w = 1: every point sees the camera
    // along the same direction, the camera's backwards (+z) axis.
    if frame.projection[3][3] == 1.0 {
        return normalize((frame.inverse_view * vec4<f32>(0.0, 0.0, 1.0, 0.0)).xyz);
    }
    return normalize(frame.camera_position.xyz - point);
}

fn bernstein(t: f32) -> vec4<f32> {
    let s = 1.0 - t;
    return vec4<f32>(s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t);
}

fn curve_point(curve: Curve, t: f32) -> vec3<f32> {
    let b = bernstein(t);
    return b.x * curve.p[0] + b.y * curve.p[1] + b.z * curve.p[2] + b.w * curve.p[3];
}

fn curve_half_width(curve: Curve, t: f32) -> f32 {
    return 0.5 * dot(bernstein(t), curve.width);
}

fn curve_color(curve: Curve, t: f32) -> vec4<f32> {
    let b = bernstein(t);
    return b.x * curve.color[0] + b.y * curve.color[1] + b.z * curve.color[2] + b.w * curve.color[3];
}

/// Unit tangent. Handles that coincide with their anchor give a zero
/// derivative at the ends, so fall back to the next control point and
/// finally to the chord.
fn curve_tangent(curve: Curve, t: f32) -> vec3<f32> {
    let s = 1.0 - t;
    let derivative = 3.0 * (s * s * (curve.p[1] - curve.p[0])
        + 2.0 * s * t * (curve.p[2] - curve.p[1])
        + t * t * (curve.p[3] - curve.p[2]));
    if length(derivative) > 1e-9 {
        return normalize(derivative);
    }
    let fallback = select(curve.p[3] - curve.p[1], curve.p[2] - curve.p[0], t > 0.5);
    if length(fallback) > 1e-9 {
        return normalize(fallback);
    }
    return normalize(curve.p[3] - curve.p[0] + vec3<f32>(1e-9, 0.0, 0.0));
}

/// Unit vector to the left of the tangent, perpendicular to the ribbon normal.
fn left_of(curve: Curve, tangent: vec3<f32>) -> vec3<f32> {
    let left = cross(curve.normal, tangent);
    if length(left) < 1e-6 {
        // The curve points straight at the camera; any perpendicular will do.
        return normalize(cross(curve.normal, vec3<f32>(0.577, 0.577, 0.577)));
    }
    return normalize(left);
}

/// Rotate `v` (lying in the shape's plane) by `angle` around the plane normal.
fn rotate_in_plane(v: vec3<f32>, normal: vec3<f32>, angle: f32) -> vec3<f32> {
    return v * cos(angle) + cross(normal, v) * sin(angle);
}

fn is_miter(joint: u32) -> bool {
    return joint == JOINT_MITER || joint == JOINT_AUTO;
}

/// Offset direction (scaled, not unit) of the ribbon edge at a joint where
/// `own` meets `other`. Miter joints move both ribbons' corners to the shared
/// miter point; everything else keeps the curve's own normal.
fn joint_offset(own: vec3<f32>, other: vec3<f32>, joint: u32) -> vec3<f32> {
    if !is_miter(joint) {
        return own;
    }
    let bisector = own + other;
    if length(bisector) < 1e-6 {
        return own;  // a 180 degree turn has no finite miter
    }
    let miter = normalize(bisector);
    let scale = 1.0 / dot(miter, own);
    if scale > MITER_LIMIT {
        return own;  // too sharp: bevel instead
    }
    return miter * scale;
}

fn miter_succeeds(own: vec3<f32>, other: vec3<f32>, joint: u32) -> bool {
    if !is_miter(joint) {
        return false;
    }
    let bisector = own + other;
    return length(bisector) >= 1e-6 && 1.0 / dot(normalize(bisector), own) <= MITER_LIMIT;
}

fn stroke_vertex(object: Object, record: StrokeCurve, vertex_index: u32) -> VertexOutput {
    var curve = load_curve(object, record.first_point);

    var out: VertexOutput;
    out.view = NO_VIEW;
    out.picture = vec2<f32>(0.0);
    out.layer = object.layer + 1.0;
    out.clip = object.clip;

    if vertex_index < RIBBON_VERTICES {
        let vertex = ribbon_vertex(object, curve, record, vertex_index);
        out.clip_position = project(vertex.world);
        out.color = faded(curve_color(curve, vertex.t), object);
        out.edge = vertex.edge;
        return out;
    }

    let fan_vertex = (vertex_index - RIBBON_VERTICES) % FAN_VERTICES;
    let at_end = vertex_index >= RIBBON_VERTICES + FAN_VERTICES;
    let t = select(0.0, 1.0, at_end);
    let center = curve_point(curve, t);
    curve = oriented(curve, center);
    let half_width = curve_half_width(curve, t);
    let tangent = curve_tangent(curve, t);
    let left = left_of(curve, tangent);

    var offset: vec3<f32>;
    var valid: bool;
    var square = false;
    if at_end && record.next_point != NO_NEIGHBOR {
        let next = load_curve(object, u32(record.next_point));
        let next_tangent = curve_tangent(next, 0.0);
        let result = joint_fan(curve, tangent, next_tangent, record.end_joint, fan_vertex);
        offset = result.xyz;
        valid = result.w > 0.0;
    } else if !at_end && record.prev_point != NO_NEIGHBOR {
        valid = false;  // the previous curve draws the shared joint
    } else {
        let cap = select(record.start_cap, record.end_cap, at_end);
        // Caps extend away from the curve: backwards at the start.
        let outward = select(-tangent, tangent, at_end);
        let result = cap_fan(left, outward, curve.normal, cap, fan_vertex);
        offset = result.xyz;
        valid = result.w > 0.0;
        square = cap == CAP_SQUARE;
    }

    if !valid {
        out.clip_position = CULLED;
        out.color = vec4<f32>(0.0);
        return out;
    }
    // Widened by one pixel and faded by coverage like the ribbon: round
    // fans and bevels from their center (edge 0) out to their rim, square
    // caps across, as the ribbon they continue. The far end of a square
    // cap is smoothed by MSAA only.
    let widen = (half_width + pixel_size(center)) / max(half_width, 1e-9);
    if square {
        let across = dot(offset, left);
        offset += left * across * (widen - 1.0);
        out.edge = across * widen;
    } else {
        offset *= widen;
        out.edge = length(offset);
    }
    out.clip_position = project(center + offset * half_width);
    out.color = faded(curve_color(curve, t), object);
    return out;
}

/// A ribbon vertex: where it is, its curve parameter, and where across the
/// ribbon it lies in half widths (see `edge` in VertexOutput).
struct RibbonVertex {
    world: vec3<f32>,
    t: f32,
    edge: f32,
};

/// The size of one pixel in world units at `world` (vertically).
fn pixel_size(world: vec3<f32>) -> f32 {
    return 2.0 * project(world).w * frame.viewport.w / frame.projection[1][1];
}

/// A ribbon vertex, one pixel beyond the stroke's half width on its side,
/// so the fragment shader can fade the edge by coverage (stroke_coverage).
fn ribbon_vertex(object: Object, base: Curve, record: StrokeCurve, vertex_index: u32) -> RibbonVertex {
    // Two triangles per segment: (a-left, a-right, b-left), (b-left, a-right, b-right).
    let segment = vertex_index / 6u;
    let corner = vertex_index % 6u;
    let at_b = corner == 2u || corner == 3u || corner == 5u;
    let on_left = corner == 0u || corner == 2u || corner == 3u;

    let t = f32(segment + select(0u, 1u, at_b)) / f32(SEGMENTS);
    let curve = oriented(base, curve_point(base, t));
    let tangent = curve_tangent(curve, t);
    var offset = left_of(curve, tangent);

    // At the ends, share the miter point with the neighbouring curve.
    if t == 0.0 && record.prev_point != NO_NEIGHBOR {
        let previous = load_curve(object, u32(record.prev_point));
        let other = left_of(curve, curve_tangent(previous, 1.0));
        offset = joint_offset(offset, other, record.start_joint);
    } else if t == 1.0 && record.next_point != NO_NEIGHBOR {
        let next = load_curve(object, u32(record.next_point));
        let other = left_of(curve, curve_tangent(next, 0.0));
        offset = joint_offset(offset, other, record.end_joint);
    }

    let side = select(-1.0, 1.0, on_left);
    let center = curve_point(curve, t);
    let half_width = curve_half_width(curve, t);
    let widened = half_width + pixel_size(center);
    let world = center + side * offset * widened;
    return RibbonVertex(world, t, side * widened / max(half_width, 1e-9));
}

/// Offset (xyz, in half widths) of a fan vertex filling the outer gap of a
/// joint; w = 0 marks an unused vertex.
fn joint_fan(curve: Curve, tangent: vec3<f32>, next_tangent: vec3<f32>, joint: u32, fan_vertex: u32) -> vec4<f32> {
    let own = left_of(curve, tangent);
    let other = left_of(curve, next_tangent);
    if miter_succeeds(own, other, joint) {
        return vec4<f32>(0.0);  // the ribbons already meet at the miter point
    }
    // The gap opens on the outside of the turn: right side for a left turn.
    let turns_left = dot(cross(tangent, next_tangent), curve.normal) > 0.0;
    let start = select(own, -own, turns_left);
    let end = select(other, -other, turns_left);
    let angle = atan2(dot(cross(start, end), curve.normal), dot(start, end));

    let triangle = fan_vertex / 3u;
    let corner = fan_vertex % 3u;
    if joint == JOINT_ROUND {
        return fan_corner(start, curve.normal, angle, triangle, corner);
    }
    // Bevel (and miters over the limit): a single triangle.
    if triangle > 0u {
        return vec4<f32>(0.0);
    }
    switch corner {
        case 0u: { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
        case 1u: { return vec4<f32>(start, 1.0); }
        default: { return vec4<f32>(end, 1.0); }
    }
}

/// Offset (xyz, in half widths) of a cap vertex; w = 0 marks an unused vertex.
fn cap_fan(left: vec3<f32>, outward: vec3<f32>, normal: vec3<f32>, cap: u32, fan_vertex: u32) -> vec4<f32> {
    let triangle = fan_vertex / 3u;
    let corner = fan_vertex % 3u;
    if cap == CAP_ROUND {
        // Half circle from `left` through `outward` to `-left`.
        let direction = select(-1.0, 1.0, dot(cross(left, outward), normal) > 0.0);
        return fan_corner(left, normal, direction * PI, triangle, corner);
    }
    if cap == CAP_SQUARE && triangle < 2u {
        // Rectangle reaching one half width beyond the end.
        var corners = array<vec3<f32>, 6>(
            left, -left, left + outward,
            -left, -left + outward, left + outward,
        );
        return vec4<f32>(corners[fan_vertex], 1.0);
    }
    return vec4<f32>(0.0);  // butt caps add nothing
}

/// Corner of triangle `triangle` in a fan around the origin that sweeps
/// `angle` radians starting from `start`.
fn fan_corner(start: vec3<f32>, normal: vec3<f32>, angle: f32, triangle: u32, corner: u32) -> vec4<f32> {
    if corner == 0u {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let step = f32(triangle + corner - 1u) / f32(FAN_TRIANGLES);
    return vec4<f32>(rotate_in_plane(start, normal, angle * step), 1.0);
}

// ---------------------------------------------------------------------------
// Shadow maps: depth only, seen from a light (the frame uniform then holds
// the light's view, so camera-facing curves face the light). Fills keep
// their exact curve test; clipping is ignored (masks are screen space);
// translucent pixels cast a shadow from half opacity up.
// ---------------------------------------------------------------------------

@fragment
fn fs_shadow(in: VertexOutput) {
    // The widened ribbon edge (stroke_coverage) casts no shadow.
    if in.color.a * stroke_coverage(in.edge, fwidth(in.edge)) < 0.5 {
        discard;
    }
}
