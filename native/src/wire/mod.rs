//! Render objects as bytes: the packets of README.md read into the render
//! object tree (robjects/) and a frame's settings.
//!
//! A `Decoder` keeps every value and node a packet defined until a packet
//! releases its id, so a node sent once is the same `Arc` in every frame
//! that names it, and the resolver skips it as it skips an unchanged
//! Python object.

pub mod driver;

use std::collections::HashMap;
use std::sync::Arc;

use glam::{DMat4, DQuat, DVec3};

use crate::composite::effects::{Bloom, Effect, ShaderEffect};
use crate::composite::frames::Samples;
use crate::error::{Error, Result};
use crate::gpu::device::Memory;
use crate::render::settings::{Camera, CameraView, ShadowMethod, ViewSettings};
use crate::robjects::values::POINTS_PER_CURVE;
use crate::robjects::{
    Fill, Kind, Light, LightKind, Material, Mesh, Path, PointBlend, PointCloud, PointLook,
    PointShape, Points, RNode, Stroke, Surface, Texture, Transform,
};

/// The first bytes of every packet.
pub const MAGIC: &[u8; 4] = b"MNMW";
/// The layout of README.md; a packet of another version is refused.
pub const VERSION: u16 = 2;

pub mod tag {
    pub const POINTS: u16 = 1;
    pub const FILL: u16 = 2;
    pub const STROKE: u16 = 3;
    pub const MESH: u16 = 4;
    pub const MATERIAL: u16 = 5;
    pub const TEXTURE: u16 = 6;
    pub const CLOUD: u16 = 7;
    pub const NODE: u16 = 16;
    pub const RELEASE: u16 = 32;
    pub const FRAME: u16 = 48;
}

/// Node kinds in a `NODE` op.
mod kind {
    pub const GROUP: u32 = 0;
    pub const CLIPPING_GROUP: u32 = 1;
    pub const SHAPE_2D: u32 = 2;
    pub const CURVE_3D: u32 = 3;
    pub const SHAPE_3D: u32 = 4;
    pub const POINTS: u32 = 5;
    pub const LIGHT: u32 = 6;
}

/// A `NODE`'s flags.
const CAST_SHADOWS: u32 = 1;
const ONE_SIDED: u32 = 2;

/// The largest frame side a packet may ask for (WebGPU's guaranteed
/// `maxTextureDimension2D`).
const MAX_FRAME_SIDE: u32 = 8192;
/// The largest shadow map side.
const MAX_SHADOW_RESOLUTION: u32 = 8192;
/// The most numbers a shader effect takes (shader_effect.rs).
const MAX_EFFECT_VALUES: usize = 16;

/// Effect kinds at the end of a `FRAME`.
mod effect {
    pub const BLOOM: u32 = 0;
    pub const SHADER: u32 = 1;
}

/// What an id stands for.
#[derive(Clone)]
enum Object {
    Points(Arc<Points>),
    Fill(Arc<Fill>),
    Stroke(Arc<Stroke>),
    Mesh(Arc<Mesh>),
    Material(Arc<Material>),
    Texture(Arc<Texture>),
    Cloud(Arc<PointCloud>),
    Node(Arc<RNode>),
}

/// What a frame is drawn with besides its tree (the `FRAME` op).
#[derive(Clone)]
pub struct FrameSpec {
    pub width: u32,
    pub height: u32,
    pub samples: Samples,
    pub shadow_resolution: u32,
    pub gpu: wgpu::PowerPreference,
    pub memory: Memory,
    /// A `TONE_MAP_*` value of color.wgsl.
    pub tone_map: u32,
    pub background: [f32; 4],
    /// The image effects, in chain order.
    pub effects: Vec<Effect>,
    pub view: ViewSettings,
}

/// One frame: its tree, the tree drawn over it (mobjects fixed in the frame)
/// with the camera that sees it, and its settings.
pub struct Frame {
    pub root: Arc<RNode>,
    pub overlay: Option<(Arc<RNode>, Camera)>,
    pub spec: FrameSpec,
}

/// Turns packets into frames, keeping what they define between them.
#[derive(Default)]
pub struct Decoder {
    objects: HashMap<u64, Object>,
}

impl Decoder {
    /// How many values and nodes are kept.
    pub fn live(&self) -> usize {
        self.objects.len()
    }

    /// Reads `packet`: defines and releases what it says, and returns its
    /// frame. A packet that is not valid changes nothing.
    pub fn read(&mut self, packet: &[u8]) -> Result<Frame> {
        let mut reader = Reader::new(packet);
        if reader.bytes(4)? != MAGIC {
            return Err(invalid("not a render packet"));
        }
        let version = reader.u16()?;
        reader.u16()?;
        if version != VERSION {
            return Err(invalid(format!(
                "render packet version {version}, this renderer reads {VERSION}"
            )));
        }
        // Defined into a staging map first: a bad packet leaves no trace.
        let mut defined: HashMap<u64, Object> = HashMap::new();
        let mut released: Vec<u64> = Vec::new();
        let mut frame = None;
        while !reader.done() {
            let tag = reader.u16()?;
            reader.u16()?;
            let length = reader.u32()? as usize;
            let mut body = Reader::new(reader.bytes(length)?);
            if frame.is_some() {
                return Err(invalid("nothing may follow a packet's FRAME"));
            }
            let lookup = Lookup {
                kept: &self.objects,
                new: &defined,
            };
            let (id, object) = match tag {
                tag::POINTS => read_points(&mut body)?,
                tag::FILL => read_fill(&mut body, &lookup)?,
                tag::STROKE => read_stroke(&mut body)?,
                tag::MESH => read_mesh(&mut body)?,
                tag::MATERIAL => read_material(&mut body, &lookup)?,
                tag::TEXTURE => read_texture(&mut body)?,
                tag::CLOUD => read_cloud(&mut body)?,
                tag::NODE => read_node(&mut body, &lookup)?,
                tag::RELEASE => {
                    let count = body.u32()? as usize;
                    body.u32()?;
                    released.extend(body.u64s(count)?);
                    continue;
                }
                tag::FRAME => {
                    frame = Some(read_frame(&mut body, &lookup)?);
                    continue;
                }
                // A newer writer's op: skipped (its length is known).
                _ => continue,
            };
            if id == 0 || self.objects.contains_key(&id) || defined.contains_key(&id) {
                return Err(invalid(format!("id {id} is defined twice")));
            }
            defined.insert(id, object);
        }
        let frame = frame.ok_or_else(|| invalid("a render packet ends with a FRAME"))?;
        self.objects.extend(defined);
        for id in released {
            self.objects.remove(&id);
        }
        Ok(frame)
    }
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Invalid(message.into())
}

// -- reading -------------------------------------------------------------------------

/// Bounds-checked little-endian reads; arrays end padded to 8 bytes.
struct Reader<'a> {
    data: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Reader { data, at: 0 }
    }

    fn done(&self) -> bool {
        self.at >= self.data.len()
    }

    fn bytes(&mut self, count: usize) -> Result<&'a [u8]> {
        let end = self
            .at
            .checked_add(count)
            .filter(|&end| end <= self.data.len())
            .ok_or_else(|| invalid("a render packet ends early"))?;
        let bytes = &self.data[self.at..end];
        self.at = end;
        Ok(bytes)
    }

    fn array(&mut self, count: usize, size: usize) -> Result<&'a [u8]> {
        let length = count
            .checked_mul(size)
            .ok_or_else(|| invalid("an array is too long"))?;
        let bytes = self.bytes(length)?;
        let padding = (8 - length % 8) % 8;
        self.bytes(padding)?;
        Ok(bytes)
    }

    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    /// An f64 that is None when NaN.
    fn maybe_f64(&mut self) -> Result<Option<f64>> {
        let value = self.f64()?;
        Ok((!value.is_nan()).then_some(value))
    }

    fn f64s(&mut self, count: usize) -> Result<Vec<f64>> {
        let bytes = self.array(count, 8)?;
        Ok(bytes
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }

    fn f32s(&mut self, count: usize) -> Result<Vec<f32>> {
        let bytes = self.array(count, 4)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }

    fn u32s(&mut self, count: usize) -> Result<Vec<u32>> {
        let bytes = self.array(count, 4)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }

    fn u64s(&mut self, count: usize) -> Result<Vec<u64>> {
        let bytes = self.array(count, 8)?;
        Ok(bytes
            .chunks_exact(8)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }

    fn vec3s(&mut self, count: usize) -> Result<Vec<[f64; 3]>> {
        Ok(rows(self.f64s(count.checked_mul(3).ok_or_else(|| invalid("too many rows"))?)?))
    }

    fn f32_rows<const N: usize>(&mut self, count: usize) -> Result<Vec<[f32; N]>> {
        let values = self.f32s(count.checked_mul(N).ok_or_else(|| invalid("too many rows"))?)?;
        Ok(rows(values))
    }

    fn color(&mut self) -> Result<[f64; 3]> {
        Ok([self.f64()?, self.f64()?, self.f64()?])
    }

    fn transform(&mut self) -> Result<Transform> {
        let kind = self.u32()?;
        self.u32()?;
        let values = self.f64s(16)?;
        if values.iter().any(|v| !v.is_finite()) {
            return Err(invalid("a transform must be finite"));
        }
        match kind {
            0 => Ok(Transform::IDENTITY),
            1 => Ok(Transform {
                position: DVec3::new(values[0], values[1], values[2]),
                rotation: DQuat::from_xyzw(values[3], values[4], values[5], values[6]),
                scale: DVec3::new(values[7], values[8], values[9]),
                affine: None,
            }),
            2 => {
                let matrix = DMat4::from_cols_slice(&values);
                if matrix.row(3) != glam::DVec4::new(0.0, 0.0, 0.0, 1.0) {
                    return Err(invalid("an affine transform's last row is 0, 0, 0, 1"));
                }
                Ok(Transform {
                    affine: Some(matrix),
                    ..Transform::IDENTITY
                })
            }
            other => Err(invalid(format!("unknown transform kind {other}"))),
        }
    }

    fn camera(&mut self) -> Result<Camera> {
        Ok(Camera {
            transform: self.transform()?,
            frame_height: self.f64()?,
            field_of_view: self.maybe_f64()?,
            near: self.f64()?,
            far: self.f64()?,
            focus_distance: self.f64()?,
            aperture: self.f64()?,
        })
    }
}

fn rows<T: Copy + Default, const N: usize>(values: Vec<T>) -> Vec<[T; N]> {
    values
        .chunks_exact(N)
        .map(|chunk| {
            let mut row = [T::default(); N];
            row.copy_from_slice(chunk);
            row
        })
        .collect()
}

fn unit_range(name: &str, values: &[f64]) -> Result<()> {
    match values.iter().find(|v| !(0.0..=1.0).contains(*v)) {
        Some(bad) => Err(invalid(format!("{name} must be in [0, 1], got {bad}"))),
        None => Ok(()),
    }
}

/// What ids name: kept from earlier packets, or defined earlier in this one.
struct Lookup<'a> {
    kept: &'a HashMap<u64, Object>,
    new: &'a HashMap<u64, Object>,
}

impl Lookup<'_> {
    fn get(&self, id: u64) -> Result<&Object> {
        self.new
            .get(&id)
            .or_else(|| self.kept.get(&id))
            .ok_or_else(|| invalid(format!("id {id} is not defined")))
    }

    fn node(&self, id: u64) -> Result<Arc<RNode>> {
        match self.get(id)? {
            Object::Node(node) => Ok(node.clone()),
            _ => Err(invalid(format!("id {id} is not a node"))),
        }
    }

    fn maybe_node(&self, id: u64) -> Result<Option<Arc<RNode>>> {
        (id != 0).then(|| self.node(id)).transpose()
    }

    fn texture(&self, id: u64) -> Result<Option<Arc<Texture>>> {
        if id == 0 {
            return Ok(None);
        }
        match self.get(id)? {
            Object::Texture(texture) => Ok(Some(texture.clone())),
            _ => Err(invalid(format!("id {id} is not a texture"))),
        }
    }
}

macro_rules! getter {
    ($name:ident, $variant:ident, $type:ty, $what:literal) => {
        fn $name(lookup: &Lookup<'_>, id: u64) -> Result<Arc<$type>> {
            match lookup.get(id)? {
                Object::$variant(value) => Ok(value.clone()),
                _ => Err(invalid(format!(concat!("id {} is not ", $what), id))),
            }
        }
    };
}
getter!(points_of, Points, Points, "points");
getter!(fill_of, Fill, Fill, "a fill");
getter!(stroke_of, Stroke, Stroke, "a stroke");
getter!(mesh_of, Mesh, Mesh, "a mesh");
getter!(material_of, Material, Material, "a material");
getter!(cloud_of, Cloud, PointCloud, "a point cloud");

// -- values --------------------------------------------------------------------------

fn read_points(body: &mut Reader<'_>) -> Result<(u64, Object)> {
    let id = body.u64()?;
    let dimension = body.u32()? as usize;
    let count = body.u32()? as usize;
    if !matches!(dimension, 2 | 3) {
        return Err(invalid("points have 2 or 3 coordinates"));
    }
    if count % POINTS_PER_CURVE != 0 {
        return Err(invalid(
            "points need four entries (anchor, handle, handle, anchor) per cubic Bezier curve",
        ));
    }
    let data = body.f64s(count * dimension)?;
    Ok((id, Object::Points(Arc::new(Points::new(data, dimension)))))
}

fn read_fill(body: &mut Reader<'_>, lookup: &Lookup<'_>) -> Result<(u64, Object)> {
    let id = body.u64()?;
    let image = lookup.texture(body.u64()?)?;
    let colors = body.u32()? as usize;
    let opacities = body.u32()? as usize;
    let colors = body.vec3s(colors)?;
    let opacities = body.f64s(opacities)?;
    if colors.is_empty() || opacities.is_empty() {
        return Err(invalid("a fill has a color and an opacity"));
    }
    unit_range("colors", colors.as_flattened())?;
    unit_range("opacities", &opacities)?;
    Ok((id, Object::Fill(Arc::new(Fill::with_image(colors, opacities, image)))))
}

fn read_stroke(body: &mut Reader<'_>) -> Result<(u64, Object)> {
    let id = body.u64()?;
    let cap = body.u32()?;
    let counts = [body.u32()?, body.u32()?, body.u32()?, body.u32()?].map(|c| c as usize);
    body.u32()?;
    let colors = body.vec3s(counts[0])?;
    let opacities = body.f64s(counts[1])?;
    let widths = body.f64s(counts[2])?;
    let joints = body.u32s(counts[3])?;
    if counts.contains(&0) {
        return Err(invalid("a stroke has a color, opacity, width and joint"));
    }
    unit_range("colors", colors.as_flattened())?;
    unit_range("opacities", &opacities)?;
    if widths.iter().any(|w| !(*w >= 0.0)) {
        return Err(invalid("stroke widths must be >= 0"));
    }
    Ok((
        id,
        Object::Stroke(Arc::new(Stroke::new(colors, opacities, widths, joints, cap))),
    ))
}

fn read_mesh(body: &mut Reader<'_>) -> Result<(u64, Object)> {
    let id = body.u64()?;
    let vertices = body.u32()? as usize;
    let indices = body.u32()? as usize;
    let flags = body.u32()?;
    body.u32()?;
    let positions = body.f32_rows::<3>(vertices)?;
    let normals = body.f32_rows::<3>(vertices)?;
    let uvs = (flags & 1 != 0)
        .then(|| body.f32_rows::<2>(vertices))
        .transpose()?;
    let tangents = (flags & 2 != 0)
        .then(|| body.f32_rows::<4>(vertices))
        .transpose()?;
    let indices = body.u32s(indices)?;
    let mesh = Mesh::new(positions, indices, normals, uvs, tangents).map_err(invalid)?;
    Ok((id, Object::Mesh(Arc::new(mesh))))
}

fn read_material(body: &mut Reader<'_>, lookup: &Lookup<'_>) -> Result<(u64, Object)> {
    let id = body.u64()?;
    let base_color = body.color()?;
    let opacity = body.f64()?;
    let metallic = body.f64()?;
    let roughness = body.f64()?;
    let emissive = body.color()?;
    let emissive_strength = body.f64()?;
    let normal_scale = body.f64()?;
    let occlusion_strength = body.f64()?;
    unit_range("base_color", &base_color)?;
    unit_range("emissive", &emissive)?;
    unit_range(
        "opacity, metallic, roughness and occlusion_strength",
        &[opacity, metallic, roughness, occlusion_strength],
    )?;
    let mut textures: [Option<Arc<Texture>>; 5] = Default::default();
    for slot in &mut textures {
        *slot = lookup.texture(body.u64()?)?;
    }
    if body.u64()? != 0 {
        return Err(Error::Unsupported(
            "surface shaders are not sent as bytes yet".into(),
        ));
    }
    let material = Material {
        base_color,
        opacity,
        metallic,
        roughness,
        emissive,
        emissive_strength,
        normal_scale,
        occlusion_strength,
        textures,
        surface_shader: None,
        ..Material::default()
    };
    Ok((id, Object::Material(Arc::new(material))))
}

fn read_texture(body: &mut Reader<'_>) -> Result<(u64, Object)> {
    let id = body.u64()?;
    let width = body.u32()?;
    let height = body.u32()?;
    let count = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or_else(|| invalid("a texture is too large"))?;
    let pixels = body.array(count, 1)?.to_vec();
    Ok((id, Object::Texture(Arc::new(Texture::new(width, height, pixels)))))
}

fn read_cloud(body: &mut Reader<'_>) -> Result<(u64, Object)> {
    let id = body.u64()?;
    let positions = body.u32()? as usize;
    let colors = body.u32()? as usize;
    let sizes = body.u32()? as usize;
    body.u32()?;
    let positions = body.f32_rows::<3>(positions)?;
    let colors = body.f32_rows::<4>(colors)?;
    let sizes = body.f32s(sizes)?;
    let n = positions.len();
    if !(colors.len() == 1 || colors.len() == n) || !(sizes.len() == 1 || sizes.len() == n) {
        return Err(invalid(
            "a point cloud has one color and size, or one per point",
        ));
    }
    if sizes.iter().any(|s| !(s.is_finite() && *s >= 0.0)) {
        return Err(invalid("sizes must be numbers >= 0"));
    }
    Ok((id, Object::Cloud(Arc::new(PointCloud::new(positions, colors, sizes)))))
}

// -- nodes ---------------------------------------------------------------------------

fn read_node(body: &mut Reader<'_>, lookup: &Lookup<'_>) -> Result<(u64, Object)> {
    let id = body.u64()?;
    let uid = body.u64()?;
    let node_kind = body.u32()?;
    let flags = body.u32()?;
    let alpha = body.f64()?;
    let transform = body.transform()?;
    let cast_shadows = flags & CAST_SHADOWS != 0;
    let kind = match node_kind {
        kind::GROUP => {
            let count = body.u32()? as usize;
            body.u32()?;
            let children = body
                .u64s(count)?
                .into_iter()
                .map(|child| lookup.node(child))
                .collect::<Result<Vec<_>>>()?;
            Kind::Group { children }
        }
        kind::CLIPPING_GROUP => Kind::ClippingGroup {
            mask: lookup.maybe_node(body.u64()?)?,
            content: lookup.maybe_node(body.u64()?)?,
            one_sided: flags & ONE_SIDED != 0,
        },
        kind::SHAPE_2D | kind::CURVE_3D => {
            let points = points_of(lookup, body.u64()?)?;
            let stroke = stroke_of(lookup, body.u64()?)?;
            let dimension = if node_kind == kind::SHAPE_2D { 2 } else { 3 };
            if points.dimension != dimension && !points.data.is_empty() {
                return Err(invalid(format!(
                    "this path's points have {dimension} coordinates"
                )));
            }
            let path = Path {
                points,
                stroke,
                cast_shadows,
            };
            if node_kind == kind::SHAPE_2D {
                Kind::Shape2D {
                    path,
                    fill: fill_of(lookup, body.u64()?)?,
                }
            } else {
                Kind::Curve3D { path }
            }
        }
        kind::SHAPE_3D => Kind::Shape3D(Surface {
            mesh: mesh_of(lookup, body.u64()?)?,
            material: material_of(lookup, body.u64()?)?,
            cast_shadows,
        }),
        kind::POINTS => {
            let cloud = cloud_of(lookup, body.u64()?)?;
            let shape = match body.u32()? {
                0 => PointShape::Disc,
                1 => PointShape::Square,
                2 => PointShape::Sphere,
                3 => PointShape::Gaussian,
                other => return Err(invalid(format!("unknown point shape {other}"))),
            };
            let blend = match body.u32()? {
                0 => PointBlend::Over,
                1 => PointBlend::Add,
                2 => PointBlend::Max,
                other => return Err(invalid(format!("unknown point blend {other}"))),
            };
            let size_in_pixels = body.u32()? != 0;
            let pixel_scale = body.f32()?;
            let min_pixels = body.f32()?;
            let max_pixels = body.f32()?;
            let outline_width = body.f32()?;
            let outline_color = [body.f32()?, body.f32()?, body.f32()?, body.f32()?];
            let glow = body.f32()?;
            let start = body.u32()?;
            let stop = body.u32()?;
            for value in [pixel_scale, min_pixels, max_pixels, outline_width, glow] {
                if !(value.is_finite() && value >= 0.0) {
                    return Err(invalid("point look values must be numbers >= 0"));
                }
            }
            let count = cloud.count() as u32;
            let stop = stop.min(count);
            Kind::Points {
                cloud,
                look: PointLook {
                    shape,
                    size_in_pixels,
                    pixel_scale,
                    min_pixels,
                    max_pixels,
                    blend,
                    outline_width,
                    outline_color,
                    glow,
                },
                start: start.min(stop),
                stop,
            }
        }
        kind::LIGHT => {
            let light_kind = match body.u32()? {
                0 => LightKind::Directional,
                1 => LightKind::Point,
                2 => LightKind::Spot,
                other => return Err(invalid(format!("unknown light kind {other}"))),
            };
            body.u32()?;
            let color = body.color()?;
            unit_range("light color", &color)?;
            let intensity = body.f64()?;
            let size = body.f64()?;
            let range = body.maybe_f64()?;
            let inner = body.maybe_f64()?;
            let outer = body.maybe_f64()?;
            Kind::Light(Light {
                kind: light_kind,
                color,
                intensity,
                size,
                cast_shadows,
                range,
                cone: inner.zip(outer),
            })
        }
        other => return Err(invalid(format!("unknown node kind {other}"))),
    };
    let node = RNode {
        uid,
        transform,
        alpha,
        kind,
    };
    Ok((id, Object::Node(Arc::new(node))))
}

// -- the frame -----------------------------------------------------------------------

fn read_frame(body: &mut Reader<'_>, lookup: &Lookup<'_>) -> Result<Frame> {
    let root = lookup.node(body.u64()?)?;
    let overlay = lookup.maybe_node(body.u64()?)?;
    let width = body.u32()?;
    let height = body.u32()?;
    let samples = match body.i32()? {
        -1 => Samples::Most,
        count @ 1.. => Samples::Count(count as u32),
        other => return Err(invalid(format!("{other} MSAA samples"))),
    };
    let shadow_resolution = body.u32()?;
    let gpu = match body.u32()? {
        0 => wgpu::PowerPreference::HighPerformance,
        1 => wgpu::PowerPreference::LowPower,
        other => return Err(invalid(format!("unknown GPU choice {other}"))),
    };
    let memory = match body.u32()? {
        0 => Memory::Compact,
        1 => Memory::Fast,
        other => return Err(invalid(format!("unknown GPU memory choice {other}"))),
    };
    let tone_map = body.u32()?;
    let shadow_method = match body.u32()? {
        0 => ShadowMethod::Pcss,
        1 => ShadowMethod::Pcf,
        other => return Err(invalid(format!("unknown shadow method {other}"))),
    };
    let background = [body.f32()?, body.f32()?, body.f32()?, body.f32()?];
    let flags = body.u32()?;
    let shadow_samples = body.u32()?;
    let shadow_share = body.u32()?;
    let shadow_index = body.u32()?;
    let view_aspect = body.maybe_f64()?;
    let jitter = [body.f64()?, body.f64()?];
    let time = body.f64()?;
    let layer_depth_step = body.f64()?;
    let exposure = body.f64()?;
    let ambient_color = body.color()?;
    let ambient_intensity = body.f64()?;
    let shadow_softness = body.f64()?;
    let camera = body.camera()?;
    let overlay_camera = body.camera()?;
    let views = body.u32()? as usize;
    body.u32()?;
    let camera_views = (0..views)
        .map(|_| {
            Ok(CameraView {
                uid: body.u64()?,
                width: body.f64()?,
                height: body.f64()?,
                camera: body.camera()?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let effects = body.u32()? as usize;
    body.u32()?;
    let effects = (0..effects)
        .map(|_| read_effect(body))
        .collect::<Result<Vec<_>>>()?;
    // WebGPU's guaranteed texture size; the pipeline checks the GPU's own.
    if !(1..=MAX_FRAME_SIDE).contains(&width) || !(1..=MAX_FRAME_SIDE).contains(&height) {
        return Err(invalid(format!(
            "a frame is 1 to {MAX_FRAME_SIDE} pixels wide and high, got {width}x{height}"
        )));
    }
    if !(1..=MAX_SHADOW_RESOLUTION).contains(&shadow_resolution) {
        return Err(invalid(format!(
            "shadow_resolution must be 1 to {MAX_SHADOW_RESOLUTION}, got {shadow_resolution}"
        )));
    }
    let view = ViewSettings {
        camera,
        camera_views,
        hide_camera_views: flags & 1 != 0,
        view_aspect,
        jitter,
        time,
        layer_depth_step,
        exposure,
        ambient_color,
        ambient_intensity,
        default_lights: flags & 2 != 0,
        shadows: flags & 4 != 0,
        shadow_softness,
        shadow_samples,
        shadow_resolution,
        shadow_method,
        shadow_share,
        shadow_index,
    };
    Ok(Frame {
        root,
        overlay: overlay.map(|node| (node, overlay_camera)),
        spec: FrameSpec {
            width,
            height,
            samples,
            shadow_resolution,
            gpu,
            memory,
            tone_map,
            background,
            effects,
            view,
        },
    })
}

/// One effect of a `FRAME`: a kind, then bloom's settings or a shader's
/// stage, code and values.
fn read_effect(body: &mut Reader<'_>) -> Result<Effect> {
    match body.u32()? {
        effect::BLOOM => {
            let levels = body.u32()?;
            let [threshold, knee, intensity, radius] =
                [body.f32()?, body.f32()?, body.f32()?, body.f32()?];
            if levels == 0
                || ![threshold, knee, intensity, radius]
                    .iter()
                    .all(|v| v.is_finite())
            {
                return Err(invalid("bloom needs a level and finite settings"));
            }
            Ok(Effect::Bloom(Bloom {
                threshold,
                knee,
                intensity,
                radius,
                levels,
            }))
        }
        effect::SHADER => {
            let frame_stage = match body.u32()? {
                0 => false,
                1 => true,
                other => return Err(invalid(format!("unknown effect stage {other}"))),
            };
            let code_length = body.u32()? as usize;
            let values = body.u32()? as usize;
            body.u32()?;
            body.u32()?;
            if values > MAX_EFFECT_VALUES {
                return Err(invalid(format!(
                    "a shader effect takes at most {MAX_EFFECT_VALUES} values, got {values}"
                )));
            }
            let code = std::str::from_utf8(body.array(code_length, 1)?)
                .map_err(|_| invalid("a shader effect's code is not UTF-8"))?
                .to_owned();
            Ok(Effect::Shader(ShaderEffect {
                code,
                frame_stage,
                values: body.f32s(values)?,
            }))
        }
        other => Err(invalid(format!("unknown effect kind {other}"))),
    }
}
