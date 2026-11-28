//! `RenderPipeline`: frames of scenes, made by the compositor from the
//! layers the renderer renders. Python drives it through
//! python/renderer.rs.
//!
//! A frame is a list of sub-frames (time weight and views; motion blur
//! averages several), each view a scene's changes (an `Update`, flat/)
//! and its `ViewSettings`. For each view the pipeline sends the changes
//! to the renderer (render/), has it render the pictures of the view's
//! camera views and composites them, then has it render the view and
//! composites the layers into the frame (`Compositor`); `Output`
//! finishes the frame and reads it back. Today the stages run one after
//! the other on the caller's thread, while up to `in_flight` frames are
//! on the GPU.
//!
//! The pipeline renders every frame it is asked for. It tells what a
//! frame shows (`frame_key`: equal scenes, equal revisions, seen with
//! equal settings give equal pictures); whether to render it at all is
//! decided before, by its caller (`FrameHold`, hold.rs).

use std::sync::Arc;

use crate::composite::effects::depth_of_field::DepthOfField;
use crate::composite::effects::Effect;
use crate::composite::output::{Output, PixelFormat};
use crate::composite::pictures::CameraViewTexture;
use crate::composite::{CompositeTarget, Compositor};
use crate::error::{Error, Result};
use crate::flat::Update;
use crate::gpu::device::{Gpu, Memory, HDR_FORMAT};
use crate::gpu::fullscreen::Blend;
use crate::render::draw::TargetSettings;
use crate::render::renderer::{Layers, Renderer};
use crate::render::settings::ViewSettings;

/// One scene seen from one camera, and the settings to see it with.
pub struct View {
    pub source: ViewSource,
    pub settings: ViewSettings,
    /// How the lit layer's HDR colors are mapped to the screen: a
    /// `ToneMapOperator` value (TONE_MAP_* in color.wgsl).
    pub tone_map: u32,
}

pub enum ViewSource {
    /// For the core's renderer: the scene's changes since it was last
    /// sent (flat/).
    Scene(Update),
    /// Rendered by another renderer (Cycles): the lit layer as RGBA half
    /// floats, linear and premultiplied, top row first, at the frame's
    /// size. The compositor treats it like the core's lit layer (lit-stage
    /// effects, tone mapping); there is no vector layer.
    Picture(Vec<u8>),
}

/// Views drawn over each other (lowest first), weighted into the frame.
pub struct SubFrame {
    pub weight: f32,
    pub views: Vec<View>,
}

/// MSAA samples per pixel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Samples {
    /// Exactly this many; the GPU must support it (`Gpu::sample_counts`).
    Count(u32),
    /// The most the GPU supports.
    Most,
}

impl Samples {
    /// The sample count on `gpu`.
    fn resolve(self, gpu: &Gpu) -> Result<u32> {
        let supported = &gpu.sample_counts;
        match self {
            Samples::Most => Ok(*supported.last().expect("1 is always supported")),
            Samples::Count(count) if supported.contains(&count) => Ok(count),
            Samples::Count(count) => Err(Error::Unsupported(format!(
                "{count} MSAA samples per pixel; this GPU renders with {supported:?}"
            ))),
        }
    }
}

/// What stays the same for every frame of a pipeline.
pub struct PipelineOptions {
    pub width: u32,
    pub height: u32,
    /// MSAA samples per pixel.
    pub samples: Samples,
    pub shadow_resolution: u32,
    /// The image effects, in chain order.
    pub effects: Vec<Effect>,
    pub in_flight: usize,
    pub pixel_format: PixelFormat,
    /// The largest page of vector records, in bytes per buffer
    /// (pack/vectors.rs); None: the most the device binds at once.
    pub page_bytes: Option<u64>,
    /// Which GPU renders: a dedicated one or an integrated one
    /// (`Gpu::shared`).
    pub gpu: wgpu::PowerPreference,
    /// How the device reserves GPU memory (`Memory`).
    pub memory: Memory,
}

pub struct RenderPipeline {
    gpu: Arc<Gpu>,
    renderer: Renderer,
    compositor: Compositor,
    /// The pictures of the camera views of the view being made.
    pictures: CameraViewTexture,
    output: Output,
    settings: TargetSettings,
    /// The background of the frame being rendered: straight RGBA, sRGB
    /// (`render`).
    background: [f32; 4],
    /// The `Frame` uniform of the last render (frame-stage effects read
    /// it).
    last_frame: Option<wgpu::Buffer>,
}

impl RenderPipeline {
    pub fn new(options: PipelineOptions) -> Result<RenderPipeline> {
        if options.in_flight < 1 {
            return Err(Error::Invalid(
                "a pipeline needs at least one frame in flight".into(),
            ));
        }
        let gpu = Gpu::shared(options.gpu, options.memory)?;
        let size = (options.width, options.height);
        let limits = gpu.device.limits();
        let page_bytes = options.page_bytes.unwrap_or_else(|| {
            limits
                .max_storage_buffer_binding_size
                .min(limits.max_buffer_size)
        });
        let settings = TargetSettings {
            width: size.0,
            height: size.1,
            samples: options.samples.resolve(&gpu)?,
            shadow_resolution: options.shadow_resolution,
        };
        Ok(RenderPipeline {
            renderer: Renderer::new(&gpu, settings, page_bytes)?,
            compositor: Compositor::new(&gpu, options.effects),
            pictures: CameraViewTexture::new(&gpu.device),
            output: Output::new(&gpu, size, options.pixel_format, options.in_flight)?,
            gpu,
            settings,
            background: [0.0; 4],
            last_frame: None,
        })
    }

    /// Render frame `index` over `background` (straight RGBA, sRGB). The
    /// views' updates are taken out of `sub_frames` and applied; whether
    /// a frame needs rendering at all is the caller's question
    /// (`frame_key`, `FrameHold`).
    pub fn render(
        &mut self,
        index: u64,
        background: [f32; 4],
        sub_frames: &mut [SubFrame],
    ) -> Result<()> {
        self.render_into(index, background, sub_frames, None)
    }

    /// `render`, finished into `target` (a canvas texture's view and
    /// format) instead of read back when given.
    pub fn render_into(
        &mut self,
        index: u64,
        background: [f32; 4],
        sub_frames: &mut [SubFrame],
        target: Option<(&wgpu::TextureView, wgpu::TextureFormat)>,
    ) -> Result<()> {
        self.background = background;
        let size = (self.settings.width, self.settings.height);
        let device = self.gpu.device.clone();
        let accumulator = self.compositor.textures.get(
            &device,
            "accumulator",
            size,
            HDR_FORMAT,
            1,
            wgpu::TextureUsages::empty(),
        );
        let accumulator_view = accumulator.create_view(&Default::default());
        for (position, sub_frame) in sub_frames.iter_mut().enumerate() {
            let first = position == 0;
            let weight = sub_frame.weight;
            if sub_frame.views.len() <= 1 {
                // One submission per sub-frame: the renderer's passes and
                // the composite share an encoder. Without a view, the
                // background alone.
                let mut encoder = device.create_command_encoder(&Default::default());
                let target = CompositeTarget {
                    view: &accumulator_view,
                    weight,
                    clear: first,
                    background: true,
                    blend: Blend::Additive,
                };
                match sub_frame.views.first_mut() {
                    Some(view) => self.composite_view(&mut encoder, view, target)?,
                    None => self.composite_empty(&mut encoder, target)?,
                }
                self.submit(encoder);
                continue;
            }
            // Several views: each is rendered and submitted on its own (the
            // renderer's layers hold one view at a time) and put over the
            // stack, which is then added to the accumulator.
            let stack = self.compositor.textures.get(
                &device,
                "view stack",
                size,
                HDR_FORMAT,
                1,
                wgpu::TextureUsages::empty(),
            );
            let stack_view = stack.create_view(&Default::default());
            for (number, view) in sub_frame.views.iter_mut().enumerate() {
                let mut encoder = device.create_command_encoder(&Default::default());
                let target = CompositeTarget {
                    view: &stack_view,
                    weight: 1.0,
                    clear: number == 0,
                    background: number == 0,
                    blend: Blend::Over,
                };
                self.composite_view(&mut encoder, view, target)?;
                self.submit(encoder);
            }
            let mut encoder = device.create_command_encoder(&Default::default());
            self.compositor.accumulate(
                &self.gpu,
                &mut encoder,
                &stack,
                &accumulator_view,
                weight,
                first,
            )?;
            self.submit(encoder);
        }

        let mut encoder = device.create_command_encoder(&Default::default());
        let frame_uniform = self
            .last_frame
            .clone()
            .ok_or_else(|| Error::Invalid("a frame needs at least one sub-frame".into()))?;
        let frame =
            self.compositor
                .frame_effects(&self.gpu, &mut encoder, &accumulator, &frame_uniform)?;
        match target {
            None => self.output.send(&self.gpu, encoder, &frame, index),
            Some((view, format)) => self.output.present(&self.gpu, encoder, &frame, view, format),
        }
    }

    pub fn gpu(&self) -> &Gpu {
        &self.gpu
    }

    /// Drop everything kept for `scene` (it is sent whole again if it
    /// comes back).
    pub fn forget(&mut self, scene: u64) {
        self.renderer.forget(scene);
    }

    /// Frames finished so far, `(index, pixels)` in submission order;
    /// with `wait`, waits for every frame on the GPU.
    pub fn finished(&mut self, wait: bool) -> Result<Vec<(u64, Vec<u8>)>> {
        self.output.finished(&self.gpu, wait)
    }

    /// What a frame over `background` made of `sub_frames` shows: equal
    /// keys promise equal frames. The key holds the background, per
    /// sub-frame its weight and per view its scene, the revision its
    /// update brings it to, its tone map and the settings' fingerprint.
    /// None with a shader effect, a surface shader in a view (either may
    /// read the time), a scene not kept yet or a picture of another
    /// renderer.
    ///
    /// Read before `render` applies the updates: a scene whose revisions
    /// all stay the same has no changes, so what it keeps is current.
    /// Read again after `render`: a scene sent for the first time has a
    /// key only once it is kept.
    pub fn frame_key(&self, background: [f32; 4], sub_frames: &[SubFrame]) -> Option<Vec<u64>> {
        if self.compositor.has_shader_effects() {
            return None;
        }
        let mut key: Vec<u64> = background.map(|c| c.to_bits() as u64).to_vec();
        for sub_frame in sub_frames {
            key.extend([
                sub_frame.weight.to_bits() as u64,
                sub_frame.views.len() as u64,
            ]);
            for view in &sub_frame.views {
                let ViewSource::Scene(update) = &view.source else {
                    return None;
                };
                let (_, uses_time) = self.renderer.state(update.scene)?;
                if uses_time {
                    return None;
                }
                key.extend([update.scene, update.revision, view.tone_map as u64]);
                view.settings.fingerprint(&mut key);
            }
        }
        Some(key)
    }

    /// Composite a picture of another renderer (`ViewSource::Picture`)
    /// into `target` as the lit layer, with an empty vector layer. Depth
    /// of field needs depths, which a picture does not bring: its
    /// renderer blurs it itself.
    fn composite_picture(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        pixels: &[u8],
        target: CompositeTarget,
    ) -> Result<()> {
        let size = (self.settings.width, self.settings.height);
        let expected = size.0 as usize * size.1 as usize * 8;
        if pixels.len() != expected {
            return Err(Error::Invalid(format!(
                "a picture of {}x{} pixels needs {expected} bytes of RGBA half floats, got {}",
                size.0,
                size.1,
                pixels.len()
            )));
        }
        // The empty scene's layers: a cleared vector layer and the frame
        // uniform the effects read.
        let empty = self
            .renderer
            .render_empty(&self.gpu, encoder, self.pictures.pictures())?;
        let lit = self.compositor.textures.get(
            &self.gpu.device,
            "picture",
            size,
            HDR_FORMAT,
            1,
            wgpu::TextureUsages::COPY_DST,
        );
        self.gpu.queue.write_texture(
            lit.as_image_copy(),
            pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(size.0 * 8),
                rows_per_image: Some(size.1),
            },
            lit.size(),
        );
        let lit = self
            .compositor
            .lit_effects(&self.gpu, encoder, &lit, &empty.frame)?;
        self.compositor.composite(
            &self.gpu,
            encoder,
            &lit,
            &empty.vector,
            target,
            self.background,
            None,
        )?;
        self.last_frame = Some(empty.frame);
        Ok(())
    }

    /// Render an empty scene and composite it into `target`.
    fn composite_empty(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target: CompositeTarget,
    ) -> Result<()> {
        let layers = self
            .renderer
            .render_empty(&self.gpu, encoder, self.pictures.pictures())?;
        self.compositor.composite(
            &self.gpu,
            encoder,
            &layers.lit,
            &layers.vector,
            target,
            self.background,
            None,
        )?;
        self.last_frame = Some(layers.frame);
        Ok(())
    }

    /// Send one view's update to the renderer, then render and composite
    /// the view into `target`. The pictures of its camera views are
    /// rendered, composited and submitted first.
    fn composite_view(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        view: &mut View,
        target: CompositeTarget,
    ) -> Result<()> {
        self.compositor.tone_map = view.tone_map;
        let update = match &mut view.source {
            ViewSource::Scene(update) => update,
            ViewSource::Picture(pixels) => return self.composite_picture(encoder, pixels, target),
        };
        let scene = update.scene;
        self.renderer.apply(Update {
            scene,
            revision: update.revision,
            changes: std::mem::take(&mut update.changes),
        })?;
        let camera_views = &view.settings.camera_views;
        if !camera_views.is_empty() {
            let size = (self.settings.width, self.settings.height);
            self.pictures
                .ensure(&self.gpu.device, camera_views.len(), size);
            for (layer, camera_view) in camera_views.iter().enumerate() {
                // Each is submitted on its own: the renderer's layers hold
                // one view at a time.
                let mut picture_encoder =
                    self.gpu.device.create_command_encoder(&Default::default());
                let layer_view = self.pictures.layer(layer).clone();
                let picture = CompositeTarget {
                    view: &layer_view,
                    weight: 1.0,
                    clear: true,
                    background: true,
                    blend: Blend::Replace,
                };
                let settings = view.settings.picture(camera_view);
                self.composite_scene(&mut picture_encoder, scene, &settings, picture)?;
                self.submit(picture_encoder);
            }
        }
        self.composite_scene(encoder, scene, &view.settings, target)
    }

    /// Have the renderer render `scene` seen with `settings`, and
    /// composite its layers into `target`.
    fn composite_scene(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        scene: u64,
        settings: &ViewSettings,
        target: CompositeTarget,
    ) -> Result<()> {
        let size = (self.settings.width, self.settings.height);
        let Layers {
            lit,
            vector,
            mesh_depth,
            vector_depth,
            frame,
        } = self.renderer.render(
            &self.gpu,
            encoder,
            scene,
            settings,
            self.pictures.pictures(),
        )?;
        let lit = self
            .compositor
            .lit_effects(&self.gpu, encoder, &lit, &frame)?;
        let camera = &settings.camera;
        let depth_of_field = (camera.aperture > 0.0).then_some(DepthOfField {
            focus_distance: camera.focus_distance as f32,
            aperture: camera.aperture as f32,
            mesh_depth: &mesh_depth,
            vector_depth: &vector_depth,
            samples: self.settings.samples,
            frame_uniform: &frame,
            size,
        });
        self.compositor.composite(
            &self.gpu,
            encoder,
            &lit,
            &vector,
            target,
            self.background,
            depth_of_field,
        )?;
        self.last_frame = Some(frame);
        Ok(())
    }

    fn submit(&mut self, encoder: wgpu::CommandEncoder) {
        self.gpu.queue.submit([encoder.finish()]);
    }
}
