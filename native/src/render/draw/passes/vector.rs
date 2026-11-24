//! The vector pass: 2D shapes, 3D curves and point clouds into the vector
//! layer, the opaque ones first, then the transparent ones back to front,
//! with their own depth and tested against the opaque meshes' depth (when
//! the frame has meshes).
//!
//! With MSAA, translucent point clouds that write no depth skip it: their
//! splats are smooth already, and blending them into every sample is most
//! of a dense cloud's cost. The transparent list is cut where they start
//! and end (`VectorGeometry::color_steps`):
//!
//! ```text
//! shapes        multisampled, resolved into the vector layer
//! points        one sample, onto the resolved layer, each covering the
//!               share of samples where no shape or mesh is in front
//! more shapes   multisampled into a cleared layer, resolved and put over
//!               the vector layer ("over" is associative, so this is the
//!               same as drawing each over it)
//! ...
//! ```

use crate::error::Result;
use crate::gpu::device::{Gpu, VECTOR_FORMAT};
use crate::gpu::fullscreen::{Blend, Fullscreen};
use crate::render::draw::geometry::vectors::{ColorStep, VectorGeometry};
use crate::render::draw::targets::RenderTargets;

#[allow(clippy::too_many_arguments)]
pub fn draw(
    gpu: &Gpu,
    encoder: &mut wgpu::CommandEncoder,
    targets: &RenderTargets,
    vectors: &mut VectorGeometry,
    fullscreen: &mut Fullscreen,
    has_meshes: bool,
    targets_generation: u64,
) -> Result<()> {
    for step in vectors.color_steps() {
        match step {
            ColorStep::Multisampled { first, segment } => {
                let color = if first {
                    targets.vector_attachment()
                } else {
                    targets.vector_over_attachment()
                };
                {
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("vectors"),
                        color_attachments: &[Some(color)],
                        depth_stencil_attachment: Some(targets.vector_depth_attachment(!first)),
                        timestamp_writes: None,
                        occlusion_query_set: None,
                        multiview_mask: None,
                    });
                    vectors.draw_multisampled(
                        gpu,
                        &mut pass,
                        targets.samples,
                        has_meshes,
                        (first, segment),
                    );
                }
                if !first {
                    let layer = wgpu::BindingResource::TextureView(&targets.vector_over_view);
                    fullscreen.run(
                        gpu,
                        encoder,
                        "vector_over.wgsl",
                        "fs_layer",
                        targets.vector_view(),
                        VECTOR_FORMAT,
                        &[layer],
                        Blend::Over,
                        false,
                    )?;
                }
            }
            ColorStep::Resolved { segment, shapes } => {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("resolved points"),
                    color_attachments: &[Some(targets.resolved_vector_attachment())],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                vectors.draw_resolved(
                    gpu,
                    &mut pass,
                    targets.samples,
                    has_meshes,
                    (segment, shapes),
                    &targets.vector_depth_view,
                    targets_generation,
                );
            }
        }
    }
    Ok(())
}
