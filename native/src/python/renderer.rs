//! `manim._native.WgpuRenderer`: the wgpu renderer behind the `Renderer`
//! protocol (manim/renderer/protocol.py). It takes what every renderer
//! takes, the root of a render object tree and a `RenderConfig`, and
//! returns the frame.
//!
//! The trees are resolved here (resolve/), so the renderer itself is only
//! ever sent each scene's changes in world space. The compositor's
//! pipeline is made for the config's pixel size, samples, shadow
//! resolution, image effects and GPU, and made again when one of them
//! changes; the scenes are then sent whole again.

use numpy::{IntoPyArray, PyArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::composite::effects::{Bloom, Effect, ShaderEffect};
use crate::composite::frames::{
    PipelineOptions, RenderPipeline, Samples, SubFrame, View, ViewSource,
};
use crate::composite::hold::FrameHold;
use crate::composite::output::PixelFormat;
use crate::error::Error;
use crate::gpu::device::Memory;
use crate::python::robjects::{node_of, transform_from_py};
use crate::render::settings::{Camera, CameraView, ShadowMethod, ViewSettings};
use crate::resolve::Resolvers;
use crate::wire::driver::Driver;

impl From<Error> for PyErr {
    fn from(error: Error) -> PyErr {
        match error {
            Error::Gpu(message) | Error::Shader(message) => PyRuntimeError::new_err(message),
            Error::Unsupported(message) => capability_error(message),
            Error::Invalid(message) => PyValueError::new_err(message),
        }
    }
}

/// The protocol's `CapabilityError` with `message`: what a renderer raises
/// when it is asked for something it cannot do.
fn capability_error(message: String) -> PyErr {
    Python::attach(|py| {
        match py
            .import("manim.renderer.protocol")
            .and_then(|protocol| protocol.getattr("CapabilityError"))
        {
            Ok(class) => PyErr::from_type(class.cast_into().expect("an exception class"), message),
            Err(error) => error,
        }
    })
}

/// The settings a pipeline is made for; a config with others needs a new
/// one.
#[derive(PartialEq)]
struct PipelineKey {
    width: u32,
    height: u32,
    samples: Samples,
    shadow_resolution: u32,
    effects: Vec<Effect>,
    gpu: String,
    gpu_memory: String,
}

#[pyclass(module = "manim._native", name = "WgpuRenderer")]
pub struct WgpuRenderer {
    pipeline: Option<(PipelineKey, RenderPipeline)>,
    /// Each scene's resolver: its trees turned into the changes sent.
    resolvers: Resolvers,
    /// The frame rendered last, returned again for a frame that shows the
    /// same (`hold`; the pipeline does not render it).
    last: Option<Vec<u8>>,
    hold: FrameHold,
    frames: u64,
    /// The packet path (`render_packet`): its own decoder, resolvers and
    /// pipeline.
    driver: Driver,
}

#[pymethods]
impl WgpuRenderer {
    #[new]
    fn new() -> Self {
        WgpuRenderer {
            pipeline: None,
            resolvers: Resolvers::default(),
            last: None,
            hold: FrameHold::default(),
            frames: 0,
            driver: Driver::default(),
        }
    }

    /// Draws the frame of a render packet (native/src/wire/README.md): the
    /// same frame `render` draws from render objects, as an `(H, W, 4)`
    /// uint8 array.
    fn render_packet<'py>(
        &mut self,
        py: Python<'py>,
        packet: &[u8],
    ) -> PyResult<Bound<'py, PyAny>> {
        let (width, height, pixels) = py.detach(|| self.driver.render(packet))?;
        let array = pixels
            .into_pyarray(py)
            .reshape([height as usize, width as usize, 4])?;
        Ok(array.into_any())
    }

    /// How many values and nodes the packet path keeps (sent and not yet
    /// released).
    #[getter]
    fn packet_objects(&self) -> usize {
        self.driver.decoder.live()
    }

    /// The tree under `root` seen with `config`: an `(H, W, 4)` uint8
    /// array, sRGB, straight alpha, first row at the top. `overlay`, a
    /// pair `(root, camera)`, is another tree (another root uid) drawn over
    /// it, seen by `camera` with the frame's other settings and without
    /// camera views: mobjects fixed in the frame.
    #[pyo3(signature = (root, config, overlay=None))]
    fn render<'py>(
        &mut self,
        py: Python<'py>,
        root: &Bound<'py, PyAny>,
        config: &Bound<'py, PyAny>,
        overlay: Option<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let key = pipeline_key(config)?;
        let (width, height) = (key.width, key.height);
        if self.pipeline.as_ref().is_none_or(|(kept, _)| *kept != key) {
            let pipeline = RenderPipeline::new(pipeline_options(&key)?)?;
            // A new pipeline keeps no scene: they are all sent whole again.
            self.pipeline = Some((key, pipeline));
            self.resolvers = Resolvers::default();
            self.last = None;
            self.hold = FrameHold::default();
        }
        let (_, pipeline) = self.pipeline.as_mut().expect("made above");
        let update = self.resolvers.sync(&node_of(root)?)?;
        for scene in self.resolvers.sweep() {
            pipeline.forget(scene);
        }
        let view = View {
            source: ViewSource::Scene(update),
            settings: view_settings(config)?,
            // The `ToneMapOperator` member's value (TONE_MAP_* in color.wgsl).
            tone_map: config.getattr("tone_map")?.getattr("value")?.extract()?,
        };
        let mut views = vec![view];
        if let Some((overlay_root, overlay_camera)) = overlay {
            let update = self.resolvers.sync(&node_of(&overlay_root)?)?;
            let mut settings = view_settings(config)?;
            settings.camera = camera(&overlay_camera)?;
            settings.camera_views = Vec::new();
            views.push(View {
                source: ViewSource::Scene(update),
                settings,
                tone_map: config.getattr("tone_map")?.getattr("value")?.extract()?,
            });
        }
        let mut sub_frames = vec![SubFrame { weight: 1.0, views }];
        let (r, g, b, a): (f32, f32, f32, f32) = config.getattr("background_rgba")?.extract()?;
        let background = [r, g, b, a];
        if !self
            .hold
            .holds(&pipeline.frame_key(background, &sub_frames))
        {
            self.frames += 1;
            pipeline.render(self.frames, background, &mut sub_frames)?;
            self.hold
                .rendered(pipeline.frame_key(background, &sub_frames));
            let (_, pixels) = pipeline
                .finished(true)?
                .pop()
                .ok_or_else(|| PyRuntimeError::new_err("the renderer returned no frame"))?;
            self.last = Some(pixels);
        }
        let pixels = self.last.clone().expect("rendered above");
        let array = pixels
            .into_pyarray(py)
            .reshape([height as usize, width as usize, 4])?;
        Ok(array.into_any())
    }
}

fn pipeline_key(config: &Bound<'_, PyAny>) -> PyResult<PipelineKey> {
    Ok(PipelineKey {
        width: config.getattr("pixel_width")?.extract()?,
        height: config.getattr("pixel_height")?.extract()?,
        samples: samples(config.getattr("msaa_samples")?.extract()?)?,
        shadow_resolution: config.getattr("shadow_resolution")?.extract()?,
        effects: config
            .getattr("effect_chain")?
            .try_iter()?
            .map(|effect| effect_of(effect?.cast::<PyTuple>()?))
            .collect::<PyResult<Vec<_>>>()?,
        gpu: config.getattr("gpu")?.extract()?,
        gpu_memory: config.getattr("gpu_memory")?.extract()?,
    })
}

/// An effect of `effect_chain` (manim/renderer/wgpu/effects.py):
/// `("bloom", threshold, knee, intensity, radius, levels)` or
/// `("shader", code, stage, values)`.
fn effect_of(effect: &Bound<'_, PyTuple>) -> PyResult<Effect> {
    let kind: String = effect.get_item(0)?.extract()?;
    match kind.as_str() {
        "bloom" => Ok(Effect::Bloom(Bloom {
            threshold: effect.get_item(1)?.extract()?,
            knee: effect.get_item(2)?.extract()?,
            intensity: effect.get_item(3)?.extract()?,
            radius: effect.get_item(4)?.extract()?,
            levels: effect.get_item(5)?.extract()?,
        })),
        "shader" => Ok(Effect::Shader(ShaderEffect {
            code: effect.get_item(1)?.extract()?,
            frame_stage: effect.get_item(2)?.extract::<String>()? == "frame",
            values: effect.get_item(3)?.extract()?,
        })),
        _ => Err(PyValueError::new_err(format!("unknown effect {kind:?}"))),
    }
}

/// `RenderConfig.msaa_samples`: a sample count, or -1 for the most the
/// GPU supports.
fn samples(value: i64) -> PyResult<Samples> {
    match value {
        -1 => Ok(Samples::Most),
        count @ 1.. => Ok(Samples::Count(count as u32)),
        other => Err(PyValueError::new_err(format!(
            "msaa_samples must be a sample count or -1 (the most the GPU supports), got {other}"
        ))),
    }
}

fn pipeline_options(key: &PipelineKey) -> PyResult<PipelineOptions> {
    let gpu = match key.gpu.as_str() {
        "high-performance" => wgpu::PowerPreference::HighPerformance,
        "low-power" => wgpu::PowerPreference::LowPower,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown GPU choice {other:?}; use \"high-performance\" or \"low-power\""
            )))
        }
    };
    let memory = match key.gpu_memory.as_str() {
        "compact" => Memory::Compact,
        "fast" => Memory::Fast,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown GPU memory choice {other:?}; use \"compact\" or \"fast\""
            )))
        }
    };
    Ok(PipelineOptions {
        width: key.width,
        height: key.height,
        samples: key.samples,
        shadow_resolution: key.shadow_resolution,
        effects: key.effects.clone(),
        in_flight: 1,
        pixel_format: PixelFormat::Rgba,
        page_bytes: None,
        gpu,
        memory,
    })
}

/// What the renderer reads from a `RenderConfig` per render.
fn view_settings(config: &Bound<'_, PyAny>) -> PyResult<ViewSettings> {
    let get = |name: &str| config.getattr(name);
    let camera_views = get("camera_views")?
        .try_iter()?
        .map(|view| {
            let view = view?;
            Ok(CameraView {
                uid: view.getattr("uid")?.extract()?,
                camera: camera(&view.getattr("camera")?)?,
                width: view.getattr("width")?.extract()?,
                height: view.getattr("height")?.extract()?,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    let ambient: (f64, f64, f64) = get("ambient_rgb")?.extract()?;
    let jitter: (f64, f64) = get("jitter")?.extract()?;
    let shadow_method = match get("shadow_method")?
        .getattr("value")?
        .extract::<String>()?
        .as_str()
    {
        "pcss" => ShadowMethod::Pcss,
        "pcf" => ShadowMethod::Pcf,
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown shadow method {other:?}"
            )))
        }
    };
    Ok(ViewSettings {
        camera: camera(&get("camera")?)?,
        camera_views,
        hide_camera_views: get("hide_camera_views")?.extract()?,
        view_aspect: get("view_aspect")?.extract()?,
        jitter: [jitter.0, jitter.1],
        time: get("time")?.extract()?,
        layer_depth_step: get("layer_depth_step")?.extract()?,
        exposure: get("exposure")?.extract()?,
        ambient_color: [ambient.0, ambient.1, ambient.2],
        ambient_intensity: get("ambient_intensity")?.extract()?,
        default_lights: get("default_lights")?.extract()?,
        shadows: get("shadows")?.extract()?,
        shadow_softness: get("shadow_softness")?.extract()?,
        shadow_samples: get("shadow_samples")?.extract()?,
        shadow_resolution: get("shadow_resolution")?.extract()?,
        shadow_method,
        shadow_share: get("shadow_share")?.extract()?,
        shadow_index: get("shadow_index")?.extract()?,
    })
}

/// A `Camera` (manim/renderer/protocol.py).
fn camera(camera: &Bound<'_, PyAny>) -> PyResult<Camera> {
    let get = |name: &str| camera.getattr(name);
    Ok(Camera {
        transform: transform_from_py(Some(&get("transform")?))?,
        frame_height: get("frame_height")?.extract()?,
        field_of_view: get("field_of_view")?.extract()?,
        near: get("near")?.extract()?,
        far: get("far")?.extract()?,
        focus_distance: get("focus_distance")?.extract()?,
        aperture: get("aperture")?.extract()?,
    })
}
