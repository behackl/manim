//! The render objects: what a scene shows at one time, as a tree of plain
//! values. This tree and the `RenderConfig` are everything a renderer is
//! given:
//!
//! ```text
//! scene side ──snapshot──▶ RNode tree ◀──reads── renderer
//! ```
//!
//! An `RNode` knows nothing of mobjects, animations or time. Any renderer
//! can read it.
//!
//! One `RNode` per scene object: `uid` (the scene object's, the same in
//! every snapshot), `transform` (relative to the parent), `alpha`
//! (multiplies the opacity of the whole subtree) and what kind of node it
//! is (`Kind`). Only groups have children.
//!
//! Change detection: values that are costly to turn into what a renderer
//! draws (points, fills, strokes, meshes, materials, particles) carry a
//! `version`. Equal versions promise equal values, so a renderer may keep
//! what it built from a value while the version holds. A new value gets a
//! version never handed out before (`next_version()`).

pub mod values;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use glam::{DMat4, DQuat, DVec3};

pub use values::{
    Fill, Instances, Material, Mesh, PointCloud, Points, Stroke, SurfaceShader, Texture,
};

/// How the points of a point cloud look (`RPointCloud`'s keywords).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointLook {
    pub shape: PointShape,
    /// Sizes are in pixels at the reference frame size (scaled by
    /// `pixel_scale`, the frame's size over the reference size, as stroke
    /// widths are); otherwise in scene units.
    pub size_in_pixels: bool,
    pub pixel_scale: f32,
    /// The drawn diameter is kept within these, in pixels.
    pub min_pixels: f32,
    pub max_pixels: f32,
    pub blend: PointBlend,
    /// A ring inside the edge, as a fraction of the diameter.
    pub outline_width: f32,
    pub outline_color: [f32; 4],
    /// A halo outside the edge, its reach as a fraction of the diameter.
    pub glow: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointShape {
    /// An antialiased disc.
    Disc = 0,
    /// A square of whole pixels, snapped to the pixel grid (OpenGL points).
    Square = 1,
    /// A disc shaded as a ball; hides the points behind it.
    Sphere = 2,
    /// A soft gaussian splat.
    Gaussian = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PointBlend {
    /// Alpha blending, in index order.
    Over = 0,
    /// Colors add up.
    Add = 1,
    /// The brightest wins, per channel.
    Max = 2,
}

impl PointLook {
    /// Square points of whole pixels, sizes in pixels at the frame's size.
    pub const PIXELS: PointLook = PointLook {
        shape: PointShape::Square,
        size_in_pixels: true,
        pixel_scale: 1.0,
        min_pixels: 1.0,
        max_pixels: 256.0,
        blend: PointBlend::Over,
        outline_width: 0.0,
        outline_color: [0.0, 0.0, 0.0, 1.0],
        glow: 0.0,
    };

    fn fingerprint(&self, into: &mut Vec<u64>) {
        let float = |value: f32| u64::from(value.to_bits());
        into.extend([
            self.shape as u64,
            self.size_in_pixels as u64,
            float(self.pixel_scale),
            float(self.min_pixels),
            float(self.max_pixels),
            self.blend as u64,
            float(self.outline_width),
            float(self.glow),
        ]);
        into.extend(self.outline_color.map(float));
    }
}

static NEXT_UID: AtomicU64 = AtomicU64::new(1);
static NEXT_VERSION: AtomicU64 = AtomicU64::new(1);

/// A uid never handed out before in this process: scene objects, render
/// objects made by hand, textures and surface shaders get one.
pub fn new_uid() -> u64 {
    NEXT_UID.fetch_add(1, Ordering::Relaxed)
}

/// A version never handed out before in this process.
pub fn next_version() -> u64 {
    NEXT_VERSION.fetch_add(1, Ordering::Relaxed)
}

/// Where a node sits relative to its parent: scaled first, then rotated,
/// then moved (`T @ R @ S`, like `Transform` in manim/utils/transform.py),
/// or, when `affine` is set, that 4x4 affine matrix (shears and mirrors
/// too: a mobject placed by a matrix); position, rotation and scale are
/// then not used.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transform {
    pub position: DVec3,
    pub rotation: DQuat,
    pub scale: DVec3,
    pub affine: Option<DMat4>,
}

impl Transform {
    pub const IDENTITY: Transform = Transform {
        position: DVec3::ZERO,
        rotation: DQuat::IDENTITY,
        scale: DVec3::ONE,
        affine: None,
    };

    pub fn matrix(&self) -> DMat4 {
        match self.affine {
            Some(matrix) => matrix,
            None => DMat4::from_scale_rotation_translation(
                self.scale,
                self.rotation.normalize(),
                self.position,
            ),
        }
    }

    /// Nothing of the node shows: scaled to nothing on some axis, or (an
    /// affine matrix) everything mapped to one point.
    pub fn is_flat(&self) -> bool {
        match self.affine {
            Some(matrix) => [matrix.x_axis, matrix.y_axis, matrix.z_axis]
                .iter()
                .all(|axis| axis.truncate().length() < 1e-9),
            None => self.scale.abs().min_element() < 1e-9,
        }
    }

    /// Its values for `RNode::fingerprint`.
    fn fingerprint(&self, into: &mut Vec<u64>) {
        let float = |value: f64| value.to_bits();
        into.extend(self.position.to_array().map(float));
        into.extend(self.rotation.to_array().map(float));
        into.extend(self.scale.to_array().map(float));
        match self.affine {
            Some(matrix) => into.extend(matrix.to_cols_array().map(float)),
            None => into.push(u64::MAX),
        }
    }
}

/// One node of the tree.
pub struct RNode {
    /// The scene object's uid: the same in every snapshot of it, so a
    /// renderer recognizes the node from frame to frame.
    pub uid: u64,
    pub transform: Transform,
    /// Multiplies the opacity of this node and everything below it
    /// (fills, strokes, materials; a light's intensity).
    pub alpha: f64,
    pub kind: Kind,
}

#[derive(Clone)]
pub enum Kind {
    /// `RGroup`: holds other nodes, draws nothing itself.
    Group { children: Vec<Arc<RNode>> },
    /// `RClippingGroup`: shows `content` only where `mask` covers it
    /// (times the mask's alpha). With `one_sided`, the mask only counts
    /// where its front faces the camera. Lights in `content` light only
    /// `content`. Without a mask or content nothing shows.
    ClippingGroup {
        mask: Option<Arc<RNode>>,
        content: Option<Arc<RNode>>,
        one_sided: bool,
    },
    /// `RShape2D`: a filled and stroked path in the local XY plane.
    Shape2D { path: Path, fill: Arc<Fill> },
    /// `RCurve3D`: a stroked path in 3D whose ribbon faces the camera.
    Curve3D { path: Path },
    /// `RPointCloud`: points drawn with the shapes and curves (in
    /// painter's order among them, unlit), as `look` says; the points
    /// `start..stop` of `cloud` show.
    Points {
        cloud: Arc<PointCloud>,
        look: PointLook,
        start: u32,
        stop: u32,
    },
    /// `RShape3D`: a lit triangle mesh.
    Shape3D(Surface),
    /// `RParticles`: many copies of one mesh.
    Particles {
        surface: Surface,
        instances: Arc<Instances>,
    },
    /// `RDirectionalLight`, `RPointLight`, `RSpotLight`.
    Light(Light),
}

/// The points and stroke of an `RShape2D` or `RCurve3D`.
#[derive(Clone)]
pub struct Path {
    pub points: Arc<Points>,
    pub stroke: Arc<Stroke>,
    /// Whether it blocks light for meshes behind it.
    pub cast_shadows: bool,
}

/// The mesh and material of an `RShape3D` or `RParticles`.
#[derive(Clone)]
pub struct Surface {
    pub mesh: Arc<Mesh>,
    pub material: Arc<Material>,
    /// Whether it blocks light (it always receives shadows).
    pub cast_shadows: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LightKind {
    /// Parallel light along the node's local -z (like the sun).
    Directional,
    /// Light in all directions from the node's position.
    Point,
    /// A point light restricted to a cone around the local -z axis.
    Spot,
}

/// A light, after glTF's KHR_lights_punctual.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    pub kind: LightKind,
    /// sRGB, as colors are written.
    pub color: [f64; 3],
    /// Scales the radiance: a white diffuse surface lit head-on by a
    /// directional light of intensity pi appears pure white.
    pub intensity: f64,
    /// How large the light appears, which softens its shadows: a radius
    /// for point and spot lights, an angular diameter in radians for
    /// directional ones.
    pub size: f64,
    pub cast_shadows: bool,
    /// Where point and spot lights fade to nothing (None: never).
    pub range: Option<f64>,
    /// Inner and outer cone angles in radians from the axis (spot lights).
    pub cone: Option<(f64, f64)>,
}

impl RNode {
    /// The children in drawing order (a clipping group's are its mask and
    /// content).
    pub fn children(&self) -> Vec<&Arc<RNode>> {
        match &self.kind {
            Kind::Group { children } => children.iter().collect(),
            Kind::ClippingGroup { mask, content, .. } => {
                mask.iter().chain(content.iter()).collect()
            }
            _ => Vec::new(),
        }
    }

    /// Equal fingerprints promise equal trees: every node's uid,
    /// transform, alpha, plain values and the versions of its versioned
    /// ones, in tree order.
    pub fn fingerprint(&self, into: &mut Vec<u64>) {
        let float = |value: f64| value.to_bits();
        into.push(self.uid);
        self.transform.fingerprint(into);
        into.push(float(self.alpha));
        match &self.kind {
            Kind::Group { children } => {
                into.extend([0, children.len() as u64]);
                for child in children {
                    child.fingerprint(into);
                }
            }
            Kind::ClippingGroup {
                mask,
                content,
                one_sided,
            } => {
                into.extend([1, *one_sided as u64]);
                for part in [mask, content] {
                    match part {
                        Some(node) => node.fingerprint(into),
                        None => into.push(u64::MAX),
                    }
                }
            }
            Kind::Shape2D { path, fill } => {
                into.extend([2, fill.version]);
                path.fingerprint(into);
            }
            Kind::Curve3D { path } => {
                into.push(3);
                path.fingerprint(into);
            }
            Kind::Points {
                cloud,
                look,
                start,
                stop,
            } => {
                into.extend([7, cloud.version, u64::from(*start), u64::from(*stop)]);
                look.fingerprint(into);
            }
            Kind::Shape3D(surface) => {
                into.push(4);
                surface.fingerprint(into);
            }
            Kind::Particles { surface, instances } => {
                into.extend([5, instances.version]);
                surface.fingerprint(into);
            }
            Kind::Light(light) => {
                into.extend([6, light.kind as u64]);
                into.extend(light.color.map(float));
                into.extend([
                    float(light.intensity),
                    float(light.size),
                    light.cast_shadows as u64,
                    light.range.map_or(u64::MAX, float),
                ]);
                let (inner, outer) = light.cone.unwrap_or((-1.0, -1.0));
                into.extend([float(inner), float(outer)]);
            }
        }
    }
}

impl Path {
    fn fingerprint(&self, into: &mut Vec<u64>) {
        into.extend([
            self.points.version,
            self.stroke.version,
            self.cast_shadows as u64,
        ]);
    }
}

impl Surface {
    fn fingerprint(&self, into: &mut Vec<u64>) {
        into.extend([
            self.mesh.version,
            self.material.version,
            self.cast_shadows as u64,
        ]);
    }
}
