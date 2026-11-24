//! Every texture one frame renders into, made again when the size changes:
//!
//! ```text
//! masks       one RGBA layer per clip scope (+ a scratch target to draw into)
//! G-buffer    4 color targets + depth, multisampled (see gbuffer.wgsl)
//! lit         multisampled HDR target of the lighting pass (and of the
//!             translucent meshes over it), resolved, with a stencil
//!             marking the pixels on edges
//! vector      multisampled premultiplied RGBA (half floats) of 2D shapes,
//!             curves and point clouds, depth-tested against the G-buffer
//!             depth, resolved; translucent point clouds are drawn onto
//!             the resolved layer, and the shapes after them into
//!             `vector over` (resolved too), which is put over it
//! ```
//!
//! The resolved `lit` and `vector` textures are the renderer's output; the
//! composer combines them into an image.

use crate::gpu::device::{
    COLOR_FORMAT, DEPTH_FORMAT, EDGE_FORMAT, GBUFFER_FORMATS, HDR_FORMAT, VECTOR_FORMAT,
};

pub struct RenderTargets {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub mask_capacity: u32,
    pub gbuffer_views: Vec<wgpu::TextureView>,
    pub depth_view: wgpu::TextureView,
    pub vector_depth_view: wgpu::TextureView,
    pub lit: wgpu::Texture,
    pub vector: wgpu::Texture,
    lit_view: wgpu::TextureView,
    vector_view: wgpu::TextureView,
    /// Shapes drawn with MSAA after resolved points, put over `vector`.
    pub vector_over_view: wgpu::TextureView,
    lit_msaa: Option<wgpu::TextureView>,
    edges: Option<wgpu::TextureView>,
    vector_msaa: Option<wgpu::TextureView>,
    mask_layers: wgpu::Texture,
    pub mask_layers_view: wgpu::TextureView,
    mask_scratch: wgpu::Texture,
    mask_scratch_view: wgpu::TextureView,
    mask_msaa: Option<wgpu::TextureView>,
}

const ATTACHMENT: wgpu::TextureUsages = wgpu::TextureUsages::RENDER_ATTACHMENT;
const SAMPLED: wgpu::TextureUsages = wgpu::TextureUsages::TEXTURE_BINDING;

impl RenderTargets {
    pub fn new(
        device: &wgpu::Device,
        width: u32,
        height: u32,
        samples: u32,
        mask_capacity: u32,
    ) -> RenderTargets {
        let texture = |label: &str, format, sample_count, usage, layers| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width,
                    height,
                    depth_or_array_layers: layers,
                },
                mip_level_count: 1,
                sample_count,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let view = |texture: &wgpu::Texture| texture.create_view(&Default::default());
        let msaa = |label: &str, format| {
            (samples > 1).then(|| view(&texture(label, format, samples, ATTACHMENT, 1)))
        };

        // G-buffer: sampled per sample by the lighting pass.
        let gbuffer_views = GBUFFER_FORMATS
            .iter()
            .enumerate()
            .map(|(index, format)| {
                view(&texture(
                    &format!("gbuffer {index}"),
                    *format,
                    samples,
                    ATTACHMENT | SAMPLED,
                    1,
                ))
            })
            .collect();
        let depth_view = view(&texture(
            "depth",
            DEPTH_FORMAT,
            samples,
            ATTACHMENT | SAMPLED,
            1,
        ));
        // The vector pass orders shapes with biased depth in its own buffer
        // and tests against the meshes' depth (above) explicitly.
        // Sampled by the depth of field (with the meshes' depth).
        let vector_depth_view = view(&texture(
            "vector depth",
            DEPTH_FORMAT,
            samples,
            ATTACHMENT | SAMPLED,
            1,
        ));

        // Resolved outputs, read by the composer.
        let output = ATTACHMENT | SAMPLED | wgpu::TextureUsages::COPY_SRC;
        let lit = texture("lit", HDR_FORMAT, 1, output, 1);
        let vector = texture("vector", VECTOR_FORMAT, 1, output, 1);
        let vector_over = texture("vector over", VECTOR_FORMAT, 1, ATTACHMENT | SAMPLED, 1);

        // One layer per clip scope, sampled by clipped content. Mask passes
        // cannot render into it while it is bound for sampling, so they
        // render into a scratch target that is copied into the layer.
        let mask_layers = texture(
            "mask layers",
            COLOR_FORMAT,
            1,
            SAMPLED | wgpu::TextureUsages::COPY_DST,
            mask_capacity,
        );
        let mask_layers_view = mask_layers.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let mask_scratch = texture(
            "mask scratch",
            COLOR_FORMAT,
            1,
            ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            1,
        );

        RenderTargets {
            width,
            height,
            samples,
            mask_capacity,
            gbuffer_views,
            depth_view,
            vector_depth_view,
            lit_view: view(&lit),
            vector_view: view(&vector),
            vector_over_view: view(&vector_over),
            lit,
            vector,
            lit_msaa: msaa("lit msaa", HDR_FORMAT),
            edges: msaa("edges", EDGE_FORMAT),
            vector_msaa: msaa("vector msaa", VECTOR_FORMAT),
            mask_scratch_view: view(&mask_scratch),
            mask_layers,
            mask_layers_view,
            mask_scratch,
            mask_msaa: msaa("mask msaa", COLOR_FORMAT),
        }
    }

    /// Transparent scratch target; mask shapes accumulate alpha.
    pub fn mask_attachment(&self) -> wgpu::RenderPassColorAttachment<'_> {
        color(&self.mask_scratch_view, self.mask_msaa.as_ref())
    }

    pub fn copy_mask_to_layer(&self, encoder: &mut wgpu::CommandEncoder, layer: u32) {
        encoder.copy_texture_to_texture(
            self.mask_scratch.as_image_copy(),
            wgpu::TexelCopyTextureInfo {
                texture: &self.mask_layers,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: 0,
                    y: 0,
                    z: layer,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: self.width,
                height: self.height,
                depth_or_array_layers: 1,
            },
        );
    }

    pub fn gbuffer_attachments(&self) -> Vec<Option<wgpu::RenderPassColorAttachment<'_>>> {
        self.gbuffer_views
            .iter()
            .map(|view| Some(clear_color(view, None)))
            .collect()
    }

    /// The lighting pass's target; with `keep`, its multisampled samples
    /// are kept for the translucent pass to draw over.
    pub fn lit_attachment(&self, keep: bool) -> wgpu::RenderPassColorAttachment<'_> {
        let mut attachment = color(&self.lit_view, self.lit_msaa.as_ref());
        if keep {
            attachment.ops.store = wgpu::StoreOp::Store;
        }
        attachment
    }

    /// The lit layer again, as the lighting pass left it, resolved anew.
    pub fn lit_over_attachment(&self) -> wgpu::RenderPassColorAttachment<'_> {
        let mut attachment = color(&self.lit_view, self.lit_msaa.as_ref());
        attachment.ops.load = wgpu::LoadOp::Load;
        attachment
    }

    /// The meshes' depth buffer as the geometry pass left it, for the
    /// translucent pass to test against and add its own depth to (after
    /// the vector pass, which tests against the opaque meshes only).
    pub fn depth_test_attachment(&self) -> wgpu::RenderPassDepthStencilAttachment<'_> {
        wgpu::RenderPassDepthStencilAttachment {
            view: &self.depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }
    }

    /// The lighting pass's stencil (None without MSAA).
    pub fn edge_attachment(&self) -> Option<wgpu::RenderPassDepthStencilAttachment<'_>> {
        self.edges
            .as_ref()
            .map(|view| wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: None,
                stencil_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(0),
                    store: wgpu::StoreOp::Discard,
                }),
            })
    }

    pub fn vector_attachment(&self) -> wgpu::RenderPassColorAttachment<'_> {
        color(&self.vector_view, self.vector_msaa.as_ref())
    }

    /// The resolved vector layer.
    pub fn vector_view(&self) -> &wgpu::TextureView {
        &self.vector_view
    }

    /// The resolved vector layer as it is, to draw onto without MSAA.
    pub fn resolved_vector_attachment(&self) -> wgpu::RenderPassColorAttachment<'_> {
        let mut attachment = clear_color(&self.vector_view, None);
        attachment.ops.load = wgpu::LoadOp::Load;
        attachment
    }

    /// Shapes after resolved points: drawn with MSAA into a cleared layer,
    /// resolved into `vector over`.
    pub fn vector_over_attachment(&self) -> wgpu::RenderPassColorAttachment<'_> {
        color(&self.vector_over_view, self.vector_msaa.as_ref())
    }

    /// The meshes' depth buffer, written by the geometry pass.
    pub fn depth_attachment(&self) -> wgpu::RenderPassDepthStencilAttachment<'_> {
        depth(&self.depth_view)
    }

    /// The vector pass's own depth buffer (painter's-order layers),
    /// cleared, or (`keep`) as the steps before left it.
    pub fn vector_depth_attachment(
        &self,
        keep: bool,
    ) -> wgpu::RenderPassDepthStencilAttachment<'_> {
        let mut attachment = depth(&self.vector_depth_view);
        if keep {
            attachment.depth_ops.as_mut().unwrap().load = wgpu::LoadOp::Load;
        }
        attachment
    }
}

fn clear_color<'a>(
    view: &'a wgpu::TextureView,
    resolve_target: Option<&'a wgpu::TextureView>,
) -> wgpu::RenderPassColorAttachment<'a> {
    wgpu::RenderPassColorAttachment {
        view,
        depth_slice: None,
        resolve_target,
        ops: wgpu::Operations {
            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
            store: wgpu::StoreOp::Store,
        },
    }
}

/// A color attachment that clears to transparent and ends up in `output`
/// (rendered into `msaa` and resolved, when multisampled).
fn color<'a>(
    output: &'a wgpu::TextureView,
    msaa: Option<&'a wgpu::TextureView>,
) -> wgpu::RenderPassColorAttachment<'a> {
    match msaa {
        None => clear_color(output, None),
        Some(msaa) => wgpu::RenderPassColorAttachment {
            view: msaa,
            depth_slice: None,
            resolve_target: Some(output),
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Discard,
            },
        },
    }
}

fn depth(view: &wgpu::TextureView) -> wgpu::RenderPassDepthStencilAttachment<'_> {
    wgpu::RenderPassDepthStencilAttachment {
        view,
        depth_ops: Some(wgpu::Operations {
            load: wgpu::LoadOp::Clear(1.0),
            store: wgpu::StoreOp::Store,
        }),
        stencil_ops: None,
    }
}
