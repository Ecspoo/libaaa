use libaaa_core::animation::DEFAULT_TEMPORAL_THRESHOLD;
use libaaa_core::engine::{
    parse_color_mode, parse_layout_mode, parse_line_height_mode, Engine, EngineRenderConfig,
};
use libaaa_core::generator::{RenderOptions, StructuredRender};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

#[allow(clippy::too_many_arguments)]
fn build_engine_config(
    cols: u32,
    size_pt: f32,
    dpi: f32,
    top_k: usize,
    temp: f32,
    color: bool,
    html: bool,
    preset: &str,
    layout: &str,
    color_mode: &str,
    invert: bool,
    gamma: f32,
    sharpen: f32,
    dither: f32,
    repeat_penalty: f32,
    kern_threshold: f32,
    embed_font: bool,
    font_name: &str,
    seed: Option<u64>,
    line_height_mode: &str,
    line_height_px: Option<f32>,
) -> PyResult<EngineRenderConfig> {
    let layout_mode = parse_layout_mode(layout).map_err(PyValueError::new_err)?;
    let parsed_color_mode = parse_color_mode(color_mode).map_err(PyValueError::new_err)?;
    let parsed_lh_mode = parse_line_height_mode(line_height_mode).map_err(PyValueError::new_err)?;

    Ok(EngineRenderConfig {
        size_pt,
        dpi,
        layout: layout_mode,
        line_height_mode: parsed_lh_mode,
        line_height_px,
        kern_threshold,
        preset: if preset.is_empty() {
            None
        } else {
            Some(preset.to_string())
        },
        whitelist: None,
        blacklist: None,
        allow_blocks: false,
        html,
        embed_font,
        font_name: font_name.to_string(),
        render: RenderOptions {
            cols,
            top_k,
            temp,
            use_color: color,
            color_mode: parsed_color_mode,
            invert,
            gamma,
            sharpen,
            dither,
            repeat_penalty,
            kern_threshold,
            seed,
        },
    })
}

/// Structured rendering output separating plain text from UTF-16 RGB color runs.
#[pyclass]
struct PyStructuredRender {
    inner: StructuredRender,
}

#[pymethods]
impl PyStructuredRender {
    #[getter]
    fn text(&self) -> &str {
        &self.inner.text
    }

    #[getter]
    fn rows(&self) -> u32 {
        self.inner.rows
    }

    #[getter]
    fn char_count(&self) -> u32 {
        self.inner.char_count
    }

    #[getter]
    fn target_width_px(&self) -> f32 {
        self.inner.target_width_px
    }

    #[getter]
    fn cell_height_px(&self) -> u32 {
        self.inner.cell_height_px
    }

    /// Returns color runs as `(utf16_start, utf16_end, r, g, b)` tuples.
    #[getter]
    fn runs(&self) -> Vec<(u32, u32, u8, u8, u8)> {
        self.inner
            .runs
            .iter()
            .map(|r| (r.utf16_start, r.utf16_end, r.r, r.g, r.b))
            .collect()
    }
}

#[pyclass]
struct PythonEngine {
    engine: Engine,
}

#[pymethods]
impl PythonEngine {
    #[new]
    fn new(font_bytes: Vec<u8>) -> PyResult<Self> {
        let engine = Engine::new(font_bytes).map_err(PyValueError::new_err)?;
        Ok(Self { engine })
    }

    /// Returns True when the loaded font has uniform monospace advance widths.
    fn is_monospace(&self) -> bool {
        self.engine.is_monospace()
    }

    /// Renders ASCII or proportional typesetting art from raw image bytes.
    /// Releases the Python GIL during rendering and caches glyph indices across calls.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        image_bytes,
        cols = 80,
        size_pt = 12.0,
        dpi = 96.0,
        top_k = 5,
        temp = 0.1,
        color = false,
        html = false,
        preset = "ascii",
        layout = "mono",
        color_mode = "compensated",
        invert = false,
        gamma = 1.0,
        sharpen = 0.35,
        dither = 0.25,
        repeat_penalty = 0.06,
        kern_threshold = 0.25,
        embed_font = true,
        font_name = "CustomFont",
        seed = None,
        line_height_mode = "hhea",
        line_height_px = None
    ))]
    fn render(
        &self,
        py: Python<'_>,
        image_bytes: &[u8],
        cols: u32,
        size_pt: f32,
        dpi: f32,
        top_k: usize,
        temp: f32,
        color: bool,
        html: bool,
        preset: &str,
        layout: &str,
        color_mode: &str,
        invert: bool,
        gamma: f32,
        sharpen: f32,
        dither: f32,
        repeat_penalty: f32,
        kern_threshold: f32,
        embed_font: bool,
        font_name: &str,
        seed: Option<u64>,
        line_height_mode: &str,
        line_height_px: Option<f32>,
    ) -> PyResult<String> {
        let cfg = build_engine_config(
            cols,
            size_pt,
            dpi,
            top_k,
            temp,
            color,
            html,
            preset,
            layout,
            color_mode,
            invert,
            gamma,
            sharpen,
            dither,
            repeat_penalty,
            kern_threshold,
            embed_font,
            font_name,
            seed,
            line_height_mode,
            line_height_px,
        )?;
        let result = py.allow_threads(|| self.engine.render_bytes(image_bytes, &cfg));
        result.map(|o| o.content).map_err(PyValueError::new_err)
    }

    /// Renders structured plain text + UTF-16 RGB color runs from raw image bytes.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        image_bytes,
        cols = 80,
        size_pt = 12.0,
        dpi = 96.0,
        top_k = 5,
        temp = 0.1,
        color = false,
        preset = "ascii",
        layout = "mono",
        color_mode = "compensated",
        invert = false,
        gamma = 1.0,
        sharpen = 0.35,
        dither = 0.25,
        repeat_penalty = 0.06,
        kern_threshold = 0.25,
        seed = None,
        line_height_mode = "hhea",
        line_height_px = None
    ))]
    fn render_structured(
        &self,
        py: Python<'_>,
        image_bytes: &[u8],
        cols: u32,
        size_pt: f32,
        dpi: f32,
        top_k: usize,
        temp: f32,
        color: bool,
        preset: &str,
        layout: &str,
        color_mode: &str,
        invert: bool,
        gamma: f32,
        sharpen: f32,
        dither: f32,
        repeat_penalty: f32,
        kern_threshold: f32,
        seed: Option<u64>,
        line_height_mode: &str,
        line_height_px: Option<f32>,
    ) -> PyResult<PyStructuredRender> {
        let cfg = build_engine_config(
            cols,
            size_pt,
            dpi,
            top_k,
            temp,
            color,
            false,
            preset,
            layout,
            color_mode,
            invert,
            gamma,
            sharpen,
            dither,
            repeat_penalty,
            kern_threshold,
            false,
            "CustomFont",
            seed,
            line_height_mode,
            line_height_px,
        )?;
        let result = py.allow_threads(|| {
            self.engine
                .render_bytes_structured_with_progress(image_bytes, &cfg, None)
        });
        result
            .map(|o| PyStructuredRender { inner: o.rendered })
            .map_err(PyValueError::new_err)
    }

    /// Renders an animated GIF, APNG, or WebP into a self-contained animated HTML document.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        anim_bytes,
        cols = 80,
        size_pt = 12.0,
        dpi = 96.0,
        top_k = 5,
        temp = 0.0,
        color = false,
        preset = "ascii",
        layout = "mono",
        color_mode = "compensated",
        invert = false,
        gamma = 1.0,
        sharpen = 0.35,
        dither = 0.25,
        repeat_penalty = 0.06,
        kern_threshold = 0.25,
        embed_font = true,
        font_name = "CustomFont",
        seed = None,
        temporal_threshold = DEFAULT_TEMPORAL_THRESHOLD,
        loop_anim = true,
        fps = None,
        line_height_mode = "hhea",
        line_height_px = None
    ))]
    fn render_animation_html(
        &self,
        py: Python<'_>,
        anim_bytes: &[u8],
        cols: u32,
        size_pt: f32,
        dpi: f32,
        top_k: usize,
        temp: f32,
        color: bool,
        preset: &str,
        layout: &str,
        color_mode: &str,
        invert: bool,
        gamma: f32,
        sharpen: f32,
        dither: f32,
        repeat_penalty: f32,
        kern_threshold: f32,
        embed_font: bool,
        font_name: &str,
        seed: Option<u64>,
        temporal_threshold: f32,
        loop_anim: bool,
        fps: Option<f32>,
        line_height_mode: &str,
        line_height_px: Option<f32>,
    ) -> PyResult<String> {
        let cfg = build_engine_config(
            cols,
            size_pt,
            dpi,
            top_k,
            temp,
            color,
            true,
            preset,
            layout,
            color_mode,
            invert,
            gamma,
            sharpen,
            dither,
            repeat_penalty,
            kern_threshold,
            embed_font,
            font_name,
            seed,
            line_height_mode,
            line_height_px,
        )?;
        let result = py.allow_threads(|| {
            self.engine
                .render_animation_bytes(anim_bytes, &cfg, temporal_threshold, loop_anim, fps)
        });
        result
            .map(|o| o.html_document.unwrap_or_default())
            .map_err(PyValueError::new_err)
    }

    /// Renders an animated GIF, APNG, or WebP into a list of `(frame_body, delay_ms)` tuples.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        anim_bytes,
        cols = 80,
        size_pt = 12.0,
        dpi = 96.0,
        top_k = 5,
        temp = 0.0,
        color = false,
        html = false,
        preset = "ascii",
        layout = "mono",
        color_mode = "compensated",
        invert = false,
        gamma = 1.0,
        sharpen = 0.35,
        dither = 0.25,
        repeat_penalty = 0.06,
        kern_threshold = 0.25,
        embed_font = false,
        font_name = "CustomFont",
        seed = None,
        temporal_threshold = DEFAULT_TEMPORAL_THRESHOLD,
        fps = None,
        line_height_mode = "hhea",
        line_height_px = None
    ))]
    fn render_animation_frames(
        &self,
        py: Python<'_>,
        anim_bytes: &[u8],
        cols: u32,
        size_pt: f32,
        dpi: f32,
        top_k: usize,
        temp: f32,
        color: bool,
        html: bool,
        preset: &str,
        layout: &str,
        color_mode: &str,
        invert: bool,
        gamma: f32,
        sharpen: f32,
        dither: f32,
        repeat_penalty: f32,
        kern_threshold: f32,
        embed_font: bool,
        font_name: &str,
        seed: Option<u64>,
        temporal_threshold: f32,
        fps: Option<f32>,
        line_height_mode: &str,
        line_height_px: Option<f32>,
    ) -> PyResult<Vec<(String, u32)>> {
        let cfg = build_engine_config(
            cols,
            size_pt,
            dpi,
            top_k,
            temp,
            color,
            html,
            preset,
            layout,
            color_mode,
            invert,
            gamma,
            sharpen,
            dither,
            repeat_penalty,
            kern_threshold,
            embed_font,
            font_name,
            seed,
            line_height_mode,
            line_height_px,
        )?;
        let result = py.allow_threads(|| {
            self.engine
                .render_animation_bytes(anim_bytes, &cfg, temporal_threshold, true, fps)
        });
        result
            .map(|o| {
                o.frames
                    .into_iter()
                    .map(|f| (f.body, f.delay_ms))
                    .collect()
            })
            .map_err(PyValueError::new_err)
    }
}

/// The `libaaa` Python native extension module.
#[pymodule]
fn libaaa(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<PythonEngine>()?;
    m.add_class::<PyStructuredRender>()?;
    Ok(())
}
