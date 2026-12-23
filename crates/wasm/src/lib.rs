use libaaa_core::engine::{
    parse_color_mode, parse_layout_mode, AnimationOutput, Engine, EngineRenderConfig,
};
use libaaa_core::generator::RenderOptions;
use wasm_bindgen::prelude::*;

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
) -> Result<EngineRenderConfig, JsValue> {
    let layout_mode = parse_layout_mode(layout).map_err(|e| JsValue::from_str(&e))?;
    let parsed_color_mode = parse_color_mode(color_mode).map_err(|e| JsValue::from_str(&e))?;

    Ok(EngineRenderConfig {
        size_pt,
        dpi,
        layout: layout_mode,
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

/// Rendered animation result returned by `WasmEngine::render_animation`.
#[wasm_bindgen]
pub struct WasmAnimation {
    inner: AnimationOutput,
}

#[wasm_bindgen]
impl WasmAnimation {
    pub fn frame_count(&self) -> usize {
        self.inner.frames.len()
    }

    pub fn frame_body(&self, index: usize) -> Option<String> {
        self.inner.frames.get(index).map(|f| f.body.clone())
    }

    pub fn frame_delay_ms(&self, index: usize) -> u32 {
        self.inner
            .frames
            .get(index)
            .map(|f| f.delay_ms)
            .unwrap_or(0)
    }

    /// Returns the self-contained animated HTML document when `html` was enabled.
    pub fn html(&self) -> Option<String> {
        self.inner.html_document.clone()
    }

    /// Fraction of cells (mono) or rows (proportional) reused via temporal anti-flicker.
    pub fn temporal_reuse_ratio(&self) -> f32 {
        self.inner.temporal.reuse_ratio()
    }
}

#[wasm_bindgen]
pub struct WasmEngine {
    engine: Engine,
}

#[wasm_bindgen]
impl WasmEngine {
    #[wasm_bindgen(constructor)]
    pub fn new(font_bytes: &[u8]) -> Result<WasmEngine, JsValue> {
        let engine = Engine::new(font_bytes.to_vec()).map_err(|e| JsValue::from_str(&e))?;
        Ok(Self { engine })
    }

    /// Renders art from raw image bytes using monospace layout.
    /// Glyph libraries and KD-Trees are cached automatically across calls.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &self,
        image_bytes: &[u8],
        cols: u32,
        size_pt: f32,
        dpi: f32,
        top_k: usize,
        temp: f32,
        color: bool,
        html: bool,
        preset: &str,
    ) -> Result<String, JsValue> {
        self.render_with_options(
            image_bytes,
            cols,
            size_pt,
            dpi,
            top_k,
            temp,
            color,
            html,
            preset,
            "mono",
            "compensated",
            false,
            1.0,
            0.35,
            0.25,
            0.06,
            0.25,
            true,
            "CustomFont",
            None,
        )
    }

    /// Full rendering API exposing proportional 1D DP layout, color modes, invert,
    /// sharpening, error diffusion, repetition penalty, kerning threshold, and RNG seed.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_options(
        &self,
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
    ) -> Result<String, JsValue> {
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
        )?;
        let out = self
            .engine
            .render_bytes(image_bytes, &cfg)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(out.content)
    }

    /// Decodes an animated GIF, APNG, or WebP and renders all frames with temporal stabilization.
    #[allow(clippy::too_many_arguments)]
    pub fn render_animation(
        &self,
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
        loop_anim: bool,
        fps_override: Option<f32>,
    ) -> Result<WasmAnimation, JsValue> {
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
        )?;
        let inner = self
            .engine
            .render_animation_bytes(anim_bytes, &cfg, temporal_threshold, loop_anim, fps_override)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(WasmAnimation { inner })
    }
}
