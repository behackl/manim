//! The WebAssembly module for browsers (feature `web`): the packet driver
//! (wire/) drawing into a `<canvas>` through the browser's WebGPU.
//!
//! ```js
//! const player = await Player.create(canvas);
//! player.render(packetBytes);   // one frame
//! ```

use wasm_bindgen::prelude::*;

use crate::gpu::device::{Gpu, Memory};
use crate::wire::driver::Driver;

/// The canvas format the frame is finished into: the output's (8-bit
/// RGBA, sRGB values written as they are).
const CANVAS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

#[wasm_bindgen]
pub struct Player {
    driver: Driver,
    surface: wgpu::Surface<'static>,
    size: (u32, u32),
    configured: Option<(u32, u32)>,
}

#[wasm_bindgen]
impl Player {
    /// A player drawing into `canvas`. Asks the browser for the GPU, so it
    /// is async.
    pub async fn create(canvas: web_sys::HtmlCanvasElement) -> Result<Player, JsError> {
        let preference = wgpu::PowerPreference::HighPerformance;
        Gpu::prepare(preference, Memory::Compact)
            .await
            .map_err(|error| JsError::new(&error.to_string()))?;
        let gpu = Gpu::shared(preference, Memory::Compact)
            .map_err(|error| JsError::new(&error.to_string()))?;
        let size = (canvas.width(), canvas.height());
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|error| JsError::new(&error.to_string()))?;
        drop(gpu);
        Ok(Player {
            driver: Driver::default(),
            surface,
            size,
            configured: None,
        })
    }

    /// Starts a new packet chunk without creating another WebGPU device or
    /// dropping the renderer, pipeline, or canvas.
    pub fn reset_stream(&mut self) {
        self.driver.decoder = Default::default();
    }

    /// Applies a packet's definitions and releases without drawing its frame.
    pub fn advance(&mut self, packet: &[u8]) -> Result<(), JsError> {
        self.driver
            .decoder
            .read(packet)
            .map(|_| ())
            .map_err(|error| JsError::new(&error.to_string()))
    }

    /// Draws the frame of `packet` into the canvas. Returns how many values
    /// and nodes the player keeps after it.
    pub fn render(&mut self, packet: &[u8]) -> Result<usize, JsError> {
        let frame = self
            .driver
            .decoder
            .read(packet)
            .map_err(|error| JsError::new(&error.to_string()))?;
        let size = (frame.spec.width, frame.spec.height);
        let gpu = Gpu::shared(frame.spec.gpu, frame.spec.memory)
            .map_err(|error| JsError::new(&error.to_string()))?;
        if self.configured != Some(size) {
            self.surface.configure(
                &gpu.device,
                &wgpu::SurfaceConfiguration {
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    format: CANVAS_FORMAT,
                    width: size.0,
                    height: size.1,
                    present_mode: wgpu::PresentMode::Fifo,
                    desired_maximum_frame_latency: 2,
                    alpha_mode: wgpu::CompositeAlphaMode::Opaque,
                    view_formats: vec![],
                    color_space: wgpu::SurfaceColorSpace::Auto,
                },
            );
            self.configured = Some(size);
            self.size = size;
        }
        let texture = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture)
            | wgpu::CurrentSurfaceTexture::Suboptimal(texture) => texture,
            other => return Err(JsError::new(&format!("no canvas texture: {other:?}"))),
        };
        let view = texture.texture.create_view(&Default::default());
        self.driver
            .draw_into(frame, (&view, CANVAS_FORMAT))
            .map_err(|error| JsError::new(&error.to_string()))?;
        gpu.queue.present(texture);
        Ok(self.driver.decoder.live())
    }
}

#[wasm_bindgen(start)]
pub fn start() {
    std::panic::set_hook(Box::new(|info| {
        web_sys::console::error_1(&format!("manim: {info}").into());
    }));
}
