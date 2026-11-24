//! The values render objects hold: paths and their styles, meshes,
//! materials, textures, surface shaders and particles. Colors are sRGB,
//! as they are written; a renderer converts them to linear light. Every
//! value is immutable once made; the versioned ones get their version
//! when they are made (see mod.rs). Values hold data only: what a
//! particular renderer derives from them is that renderer's business.
//!
//! TODO: values never change once made, so `Points::bounds()` and the
//! other heavy computations on them could be computed once on first use
//! and kept with the value. Benchmark whether that gains anything where
//! they are called more than once; keep it only where it does.

use std::sync::{Arc, OnceLock};

use glam::DVec3;

use super::{new_uid, next_version};

/// Points per cubic Bezier curve: anchor, handle, handle, anchor.
pub const POINTS_PER_CURVE: usize = 4;
/// Points closer than this are the same point (where subpaths join).
pub const TOLERANCE_FOR_POINT_EQUALITY: f64 = 1e-6;

/// Points of cubic Bezier curves, four per curve, `dimension` (2 or 3)
/// numbers per point, row by row. A new subpath starts wherever a curve
/// does not start where the one before ended.
pub struct Points {
    pub version: u64,
    pub data: Vec<f64>,
    pub dimension: usize,
}

impl Points {
    pub fn new(data: Vec<f64>, dimension: usize) -> Points {
        Points {
            version: next_version(),
            data,
            dimension,
        }
    }

    /// The smallest box (lowest, highest corner) around every point, in
    /// the path's own space; None without points. A cubic curve lies
    /// inside the hull of its four points, so the curves lie inside it too.
    pub fn bounds(&self) -> Option<(DVec3, DVec3)> {
        let mut points = (0..self.count()).map(|index| self.point(index));
        let first = points.next()?;
        Some(points.fold((first, first), |(low, high), point| {
            (low.min(point), high.max(point))
        }))
    }

    pub fn count(&self) -> usize {
        self.data.len() / self.dimension.max(1)
    }

    /// Point `index` in 3D (z = 0 for 2D points).
    pub fn point(&self, index: usize) -> DVec3 {
        let at = &self.data[index * self.dimension..(index + 1) * self.dimension];
        DVec3::new(at[0], at[1], if self.dimension == 3 { at[2] } else { 0.0 })
    }
}

/// The data of a point cloud: `positions` in the node's local space,
/// `colors` (sRGB and straight alpha) and `sizes` (diameters, in the units
/// of the node's `PointLook`), each one for every point or one per point.
/// How the points look is the node's (`Kind::Points`), not the data's: a
/// look that animates keeps the data.
pub struct PointCloud {
    pub version: u64,
    pub positions: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 4]>,
    pub sizes: Vec<f32>,
    /// `bounds()`, computed on first use: a cloud that moves (its node's
    /// transform changes) is boxed anew every frame, its points never.
    bounds: OnceLock<Option<(DVec3, DVec3)>>,
}

impl PointCloud {
    pub fn new(positions: Vec<[f32; 3]>, colors: Vec<[f32; 4]>, sizes: Vec<f32>) -> PointCloud {
        PointCloud {
            version: next_version(),
            positions,
            colors,
            sizes,
            bounds: OnceLock::new(),
        }
    }

    /// Point `index`'s size.
    pub fn size(&self, index: usize) -> f32 {
        match self.sizes.len() {
            0 => 1.0,
            1 => self.sizes[0],
            _ => self.sizes[index],
        }
    }

    /// The largest size (how far points reach past the box of their centers).
    pub fn largest_size(&self) -> f32 {
        self.sizes.iter().copied().fold(0.0, f32::max)
    }

    pub fn count(&self) -> usize {
        self.positions.len()
    }

    /// Point `index`'s color.
    pub fn color(&self, index: usize) -> [f32; 4] {
        match self.colors.len() {
            1 => self.colors[0],
            _ => self.colors[index],
        }
    }

    /// The smallest box (lowest, highest corner) around every point, in
    /// the node's own space; None without points.
    pub fn bounds(&self) -> Option<(DVec3, DVec3)> {
        *self.bounds.get_or_init(|| {
            let mut points = self.positions.iter().map(|p| DVec3::from(p.map(f64::from)));
            let first = points.next()?;
            Some(points.fold((first, first), |(low, high), point| {
                (low.min(point), high.max(point))
            }))
        })
    }
}

/// A fill: one color and opacity, or lists of them spread evenly over the
/// points (a gradient along the path), and optionally an image the colors
/// tint, stretched over the shape's local box around its origin.
pub struct Fill {
    pub version: u64,
    pub colors: Vec<[f64; 3]>,
    pub opacities: Vec<f64>,
    pub image: Option<Arc<Texture>>,
}

impl Fill {
    pub fn new(colors: Vec<[f64; 3]>, opacities: Vec<f64>) -> Fill {
        Fill::with_image(colors, opacities, None)
    }

    pub fn with_image(
        colors: Vec<[f64; 3]>,
        opacities: Vec<f64>,
        image: Option<Arc<Texture>>,
    ) -> Fill {
        Fill {
            version: next_version(),
            colors,
            opacities,
            image,
        }
    }
}

/// A stroke: colors, opacities and widths are one value or a list spread
/// over the points; `joints` (`LineJointType` values) one value or a list
/// spread over the curves; one `cap` (a `CapStyleType` value). Widths are in
/// Manim's units: 4 is 0.04 world units (`STROKE_WIDTH_SCALE`).
pub struct Stroke {
    pub version: u64,
    pub colors: Vec<[f64; 3]>,
    pub opacities: Vec<f64>,
    pub widths: Vec<f64>,
    pub joints: Vec<u32>,
    pub cap: u32,
}

/// World units per unit of stroke width.
pub const STROKE_WIDTH_SCALE: f64 = 0.01;

impl Stroke {
    pub fn new(
        colors: Vec<[f64; 3]>,
        opacities: Vec<f64>,
        widths: Vec<f64>,
        joints: Vec<u32>,
        cap: u32,
    ) -> Stroke {
        Stroke {
            version: next_version(),
            colors,
            opacities,
            widths,
            joints,
            cap,
        }
    }
}

/// An indexed triangle mesh in local coordinates, with a normal per
/// vertex. Tangents (xyz and the handedness in w, as in glTF) are only
/// needed for normal maps.
pub struct Mesh {
    pub version: u64,
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub tangents: Option<Vec<[f32; 4]>>,
    /// Three per triangle.
    pub indices: Vec<u32>,
}

impl Mesh {
    /// A mesh. Fails when the indices do not make triangles of the
    /// vertices, or when there is not one normal per vertex.
    pub fn new(
        positions: Vec<[f32; 3]>,
        indices: Vec<u32>,
        normals: Vec<[f32; 3]>,
        uvs: Option<Vec<[f32; 2]>>,
        tangents: Option<Vec<[f32; 4]>>,
    ) -> Result<Mesh, String> {
        if !indices.len().is_multiple_of(3) {
            return Err(format!(
                "indices must form triangles, got {} indices",
                indices.len()
            ));
        }
        if indices
            .iter()
            .any(|&index| index as usize >= positions.len())
        {
            return Err("an index points past the last vertex".into());
        }
        if normals.len() != positions.len() {
            return Err(format!(
                "one normal per vertex expected, got {} normals for {} vertices",
                normals.len(),
                positions.len()
            ));
        }
        Ok(Mesh {
            version: next_version(),
            positions,
            normals,
            uvs,
            tangents,
            indices,
        })
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// A glTF 2.0 metallic-roughness material (`PbrMaterial`). Factors are
/// multiplied with their texture where one is set. The textures are base
/// color (sRGB RGBA), metallic-roughness (linear, roughness in G,
/// metallic in B), normal (tangent space), occlusion (linear, in R) and
/// emissive (sRGB RGB).
pub struct Material {
    pub version: u64,
    /// sRGB.
    pub base_color: [f64; 3],
    pub opacity: f64,
    pub metallic: f64,
    pub roughness: f64,
    /// sRGB.
    pub emissive: [f64; 3],
    pub emissive_strength: f64,
    pub normal_scale: f64,
    pub occlusion_strength: f64,
    pub textures: [Option<Arc<Texture>>; 5],
    pub surface_shader: Option<Arc<SurfaceShader>>,
}

impl Default for Material {
    /// `PbrMaterial()`: white, half rough, not metallic, no textures.
    fn default() -> Material {
        Material {
            version: next_version(),
            base_color: [1.0; 3],
            opacity: 1.0,
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0; 3],
            emissive_strength: 1.0,
            normal_scale: 1.0,
            occlusion_strength: 1.0,
            textures: Default::default(),
            surface_shader: None,
        }
    }
}

/// An RGBA8 image, first row at the top. Its `uid` lets a renderer upload
/// it once however many materials share it.
pub struct Texture {
    pub uid: u64,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl Texture {
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Texture {
        assert_eq!(pixels.len(), (4 * width * height) as usize, "RGBA8 pixels");
        Texture {
            uid: new_uid(),
            width,
            height,
            pixels,
        }
    }
}

/// WGSL defining `fn shade(surface: Surface, in: SurfaceInput) -> Surface`,
/// which changes a mesh's surface per pixel before lighting. Its `uid`
/// lets a renderer compile it once.
pub struct SurfaceShader {
    pub uid: u64,
    pub code: String,
}

impl SurfaceShader {
    pub fn new(code: String) -> SurfaceShader {
        SurfaceShader {
            uid: new_uid(),
            code,
        }
    }
}

/// The copies of `RParticles`: per particle a position, a rotation (a
/// quaternion w, x, y, z), a scale, and r, g, b and a glow that tint the
/// material. A particle scaled to nothing on any axis is not drawn.
pub struct Instances {
    pub version: u64,
    pub positions: Vec<[f64; 3]>,
    pub rotations: Vec<[f64; 4]>,
    pub scales: Vec<[f64; 3]>,
    pub colors: Vec<[f64; 4]>,
}

impl Instances {
    pub fn new(
        positions: Vec<[f64; 3]>,
        rotations: Vec<[f64; 4]>,
        scales: Vec<[f64; 3]>,
        colors: Vec<[f64; 4]>,
    ) -> Instances {
        Instances {
            version: next_version(),
            positions,
            rotations,
            scales,
            colors,
        }
    }

    /// How many particles there are (the shortest of the four lists).
    pub fn count(&self) -> usize {
        self.positions
            .len()
            .min(self.rotations.len())
            .min(self.scales.len())
            .min(self.colors.len())
    }
}
