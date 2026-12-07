//! A renderer driven by packets: the resolvers and the compositor's
//! pipeline behind one call, `render(packet) -> pixels`. It knows no
//! Python, so the Python module and a WebAssembly module drive it alike.

use crate::composite::effects::Effect;
use crate::composite::frames::{
    PipelineOptions, RenderPipeline, Samples, SubFrame, View, ViewSource,
};
use crate::composite::hold::FrameHold;
use crate::composite::output::PixelFormat;
use crate::error::{Error, Result};
use crate::gpu::device::Memory;
use crate::resolve::Resolvers;

use super::{Decoder, Frame, FrameSpec};

/// The settings a pipeline is made for; a frame with others needs a new one.
#[derive(PartialEq)]
struct PipelineKey {
    width: u32,
    height: u32,
    samples: Samples,
    shadow_resolution: u32,
    effects: Vec<Effect>,
    gpu: wgpu::PowerPreference,
    memory: Memory,
}

impl PipelineKey {
    fn of(spec: &FrameSpec) -> PipelineKey {
        PipelineKey {
            width: spec.width,
            height: spec.height,
            samples: spec.samples,
            shadow_resolution: spec.shadow_resolution,
            effects: spec.effects.clone(),
            gpu: spec.gpu,
            memory: spec.memory,
        }
    }

    fn options(&self) -> PipelineOptions {
        PipelineOptions {
            width: self.width,
            height: self.height,
            samples: self.samples,
            shadow_resolution: self.shadow_resolution,
            effects: self.effects.clone(),
            in_flight: 1,
            pixel_format: PixelFormat::Rgba,
            page_bytes: None,
            gpu: self.gpu,
            memory: self.memory,
        }
    }
}

#[derive(Default)]
pub struct Driver {
    pub decoder: Decoder,
    pipeline: Option<(PipelineKey, RenderPipeline)>,
    resolvers: Resolvers,
    /// The frame rendered last, returned again for a frame that shows the
    /// same (`hold`).
    last: Option<Vec<u8>>,
    hold: FrameHold,
    frames: u64,
}

impl Driver {
    /// Reads `packet` and draws its frame: RGBA8, sRGB, straight alpha,
    /// first row at the top, `(width, height)` as the frame says.
    pub fn render(&mut self, packet: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
        let frame = self.decoder.read(packet)?;
        self.draw(frame)
    }

    pub fn draw(&mut self, frame: Frame) -> Result<(u32, u32, Vec<u8>)> {
        let (width, height) = (frame.spec.width, frame.spec.height);
        if self.present(frame, None)? {
            let (_, pipeline) = self.pipeline.as_mut().expect("made by present");
            let (_, pixels) = pipeline
                .finished(true)?
                .pop()
                .ok_or_else(|| Error::Gpu("the renderer returned no frame".into()))?;
            self.last = Some(pixels);
        }
        let pixels = self.last.clone().expect("rendered above or before");
        Ok((width, height, pixels))
    }

    /// Reads `packet` and draws its frame into `target` (a canvas texture's
    /// view and format). False when the frame shows what the last one
    /// showed (nothing is drawn; the canvas keeps it).
    pub fn render_into(
        &mut self,
        packet: &[u8],
        target: (&wgpu::TextureView, wgpu::TextureFormat),
    ) -> Result<bool> {
        let frame = self.decoder.read(packet)?;
        self.present(frame, Some(target))
    }

    /// Draws an already read `frame` into `target` (see `render_into`).
    pub fn draw_into(
        &mut self,
        frame: Frame,
        target: (&wgpu::TextureView, wgpu::TextureFormat),
    ) -> Result<bool> {
        self.present(frame, Some(target))
    }

    /// The GPU device the pipeline renders with (after a first frame).
    pub fn gpu(&self) -> Option<&crate::gpu::device::Gpu> {
        self.pipeline.as_ref().map(|(_, pipeline)| pipeline.gpu())
    }

    /// Resolves and renders `frame`; true when it rendered (not held).
    fn present(
        &mut self,
        frame: Frame,
        target: Option<(&wgpu::TextureView, wgpu::TextureFormat)>,
    ) -> Result<bool> {
        let Frame {
            root,
            overlay,
            spec,
        } = frame;
        let key = PipelineKey::of(&spec);
        if self.pipeline.as_ref().is_none_or(|(kept, _)| *kept != key) {
            let pipeline = RenderPipeline::new(key.options())?;
            // A new pipeline keeps no scene: they are all sent whole again.
            self.pipeline = Some((key, pipeline));
            self.resolvers = Resolvers::default();
            self.last = None;
            self.hold = FrameHold::default();
        }
        let (_, pipeline) = self.pipeline.as_mut().expect("made above");
        let update = self.resolvers.sync(&root)?;
        for scene in self.resolvers.sweep() {
            pipeline.forget(scene);
        }
        let mut views = vec![View {
            source: ViewSource::Scene(update),
            settings: spec.view.clone(),
            tone_map: spec.tone_map,
        }];
        if let Some((overlay_root, camera)) = overlay {
            let update = self.resolvers.sync(&overlay_root)?;
            let mut settings = spec.view.clone();
            settings.camera = camera;
            settings.camera_views = Vec::new();
            views.push(View {
                source: ViewSource::Scene(update),
                settings,
                tone_map: spec.tone_map,
            });
        }
        let mut sub_frames = vec![SubFrame { weight: 1.0, views }];
        // A canvas shows the frame it was given last: every frame is drawn.
        let held = target.is_none()
            && self.last.is_some()
            && self
                .hold
                .holds(&pipeline.frame_key(spec.background, &sub_frames));
        if held {
            return Ok(false);
        }
        self.frames += 1;
        pipeline.render_into(self.frames, spec.background, &mut sub_frames, target)?;
        self.hold
            .rendered(pipeline.frame_key(spec.background, &sub_frames));
        Ok(true)
    }
}
