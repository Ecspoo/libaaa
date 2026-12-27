use libaaa_core::animation::decode_animation_rgba_frames;
use libaaa_core::engine::{
    parse_color_mode, parse_layout_mode, parse_line_height_mode, AnimationOutput, Engine,
    EngineRenderConfig,
};
use libaaa_core::font::{
    extract_font_face as core_extract_font_face, inspect_font as core_inspect_font,
    parse_variations, FontLoadOptions, LineHeightMode,
};
use libaaa_core::generator::{RenderOptions, StructuredRender};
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
    line_height_mode: Option<String>,
    line_height_px: Option<f32>,
    whitelist: Option<String>,
) -> Result<EngineRenderConfig, String> {
    let layout_mode = parse_layout_mode(layout)?;
    let parsed_color_mode = parse_color_mode(color_mode)?;
    let parsed_line_height_mode = match line_height_mode.as_deref() {
        Some(m) => parse_line_height_mode(m)?,
        None => LineHeightMode::Hhea,
    };

    let (resolved_preset, resolved_whitelist, allow_blocks) = match whitelist {
        Some(w) if !w.is_empty() => (None, Some(w), true),
        _ => (
            if preset.is_empty() {
                None
            } else {
                Some(preset.to_string())
            },
            None,
            false,
        ),
    };

    Ok(EngineRenderConfig {
        size_pt,
        dpi,
        layout: layout_mode,
        line_height_mode: parsed_line_height_mode,
        line_height_px,
        kern_threshold,
        preset: resolved_preset,
        whitelist: resolved_whitelist,
        blacklist: None,
        allow_blocks,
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

/// Decoded source RGBA frames for frame-synchronized original-image preview in browsers.
#[wasm_bindgen]
pub struct WasmSourceFrames {
    width: u32,
    height: u32,
    frames: Vec<Vec<u8>>,
}

#[wasm_bindgen]
impl WasmSourceFrames {
    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    pub fn frame_rgba(&self, index: usize) -> Option<Vec<u8>> {
        self.frames.get(index).cloned()
    }
}

/// Inspects a standalone TTF/OTF or TTC/OTC font collection and returns JSON metadata
/// (`{ isCollection, faces: [{ index, family, style, isMonospace, isVariable, axes, namedInstances }] }`).
#[wasm_bindgen]
pub fn inspect_font(font_bytes: &[u8]) -> Result<String, JsValue> {
    let info = core_inspect_font(font_bytes).map_err(|e| JsValue::from_str(&e))?;
    Ok(info.to_json())
}

/// Extracts a single face at `face_index` from a TTC/OTC font collection into a standalone
/// `.ttf`/`.otf` byte buffer suitable for browser `FontFace` loading or caching.
#[wasm_bindgen]
pub fn extract_font_face(font_bytes: &[u8], face_index: u32) -> Result<Vec<u8>, JsValue> {
    core_extract_font_face(font_bytes, face_index).map_err(|e| JsValue::from_str(&e))
}

/// Decodes all composited RGBA frames of an animated GIF/APNG/WebP, optionally capping the
/// longer edge to `max_dim` pixels.
#[wasm_bindgen]
pub fn decode_source_frames(bytes: &[u8], max_dim: u32) -> Result<WasmSourceFrames, JsValue> {
    let (width, height, frames) =
        decode_animation_rgba_frames(bytes, max_dim).map_err(|e| JsValue::from_str(&e))?;
    Ok(WasmSourceFrames {
        width,
        height,
        frames,
    })
}

/// Structured rendering output returned by `WasmEngine::render_structured`, separating plain
/// text from packed UTF-16 RGB color runs (`[utf16_start, utf16_end, 0xRRGGBB, ...]`).
#[wasm_bindgen]
pub struct WasmStructuredRender {
    inner: StructuredRender,
}

#[wasm_bindgen]
impl WasmStructuredRender {
    pub fn text(&self) -> String {
        self.inner.text.clone()
    }

    pub fn rows(&self) -> u32 {
        self.inner.rows
    }

    pub fn char_count(&self) -> u32 {
        self.inner.char_count
    }

    pub fn target_width_px(&self) -> f32 {
        self.inner.target_width_px
    }

    pub fn cell_height_px(&self) -> f32 {
        self.inner.cell_height_px
    }

    pub fn run_count(&self) -> usize {
        self.inner.runs.len()
    }

    /// Returns a packed `Uint32Array` of triples `[utf16_start, utf16_end, (r << 16) | (g << 8) | b]`
    /// for zero-overhead transfer to rich-text consumers such as Figma `TextNode.setRangeFills`.
    pub fn runs_packed(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.inner.runs.len() * 3);
        for run in &self.inner.runs {
            out.push(run.utf16_start);
            out.push(run.utf16_end);
            out.push(((run.r as u32) << 16) | ((run.g as u32) << 8) | (run.b as u32));
        }
        out
    }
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

    /// Creates a `WasmEngine` selecting a specific `face_index` inside a TTC/OTC collection and
    /// optional variable-font coordinates formatted as `"wght=700,wdth=100"` (empty for defaults).
    pub fn from_options(
        font_bytes: &[u8],
        face_index: u32,
        variations: &str,
    ) -> Result<WasmEngine, JsValue> {
        let parsed_vars = parse_variations(variations).map_err(|e| JsValue::from_str(&e))?;
        let opts = FontLoadOptions {
            face_index,
            variations: parsed_vars,
        };
        let engine = Engine::with_options(font_bytes.to_vec(), opts)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(Self { engine })
    }

    /// Updates active variable-font axis coordinates in-place (e.g. `"wght=700"` or `""` for defaults)
    /// without re-transferring font bytes across the JS/WASM boundary.
    pub fn set_variations(&mut self, variations: &str) -> Result<(), JsValue> {
        let parsed_vars = parse_variations(variations).map_err(|e| JsValue::from_str(&e))?;
        self.engine
            .set_variations(parsed_vars)
            .map_err(|e| JsValue::from_str(&e))
    }

    /// Returns the active face index inside a TTC/OTC collection (`0` for standalone fonts).
    pub fn face_index(&self) -> u32 {
        self.engine.face_index()
    }

    /// Returns `true` when the loaded font face & variation instance has uniform monospace advance widths.
    pub fn is_monospace(&self) -> bool {
        self.engine.is_monospace()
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
            None,
            None,
            None,
            None,
        )
    }

    /// Full rendering API exposing proportional 1D DP layout, color modes, invert,
    /// sharpening, error diffusion, repetition penalty, kerning threshold, RNG seed,
    /// an optional JS progress callback `(progress: number) => void` in `[0, 1]`,
    /// optional line-height controls (`"hhea"` | `"typo"` / `"auto"` | `"win"`, plus explicit `line_height_px`),
    /// and an optional custom character `whitelist` (overrides `preset` and allows block glyphs when non-empty).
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
        on_progress: Option<js_sys::Function>,
        line_height_mode: Option<String>,
        line_height_px: Option<f32>,
        whitelist: Option<String>,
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
            line_height_mode,
            line_height_px,
            whitelist,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        let mut js_cb = |p: f32| {
            if let Some(ref f) = on_progress {
                let _ = f.call1(&JsValue::NULL, &JsValue::from_f64(p as f64));
            }
        };
        let cb_opt: Option<&mut dyn FnMut(f32)> = if on_progress.is_some() {
            Some(&mut js_cb)
        } else {
            None
        };
        let out = self
            .engine
            .render_bytes_with_progress(image_bytes, &cfg, cb_opt)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(out.content)
    }

    /// Renders structured plain text + packed UTF-16 RGB color runs (ideal for Figma `TextNode`s
    /// and native rich-text consumers), optionally reporting real progress `[0, 1]` via `on_progress`,
    /// configuring line-height calculation (`"hhea"` | `"typo"` / `"auto"` | `"win"`, plus explicit `line_height_px`),
    /// and supplying a custom character `whitelist` (overrides `preset` and allows block glyphs when non-empty).
    #[allow(clippy::too_many_arguments)]
    pub fn render_structured(
        &self,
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
        on_progress: Option<js_sys::Function>,
        line_height_mode: Option<String>,
        line_height_px: Option<f32>,
        whitelist: Option<String>,
    ) -> Result<WasmStructuredRender, JsValue> {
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
            whitelist,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        let mut js_cb = |p: f32| {
            if let Some(ref f) = on_progress {
                let _ = f.call1(&JsValue::NULL, &JsValue::from_f64(p as f64));
            }
        };
        let cb_opt: Option<&mut dyn FnMut(f32)> = if on_progress.is_some() {
            Some(&mut js_cb)
        } else {
            None
        };
        let out = self
            .engine
            .render_bytes_structured_with_progress(image_bytes, &cfg, cb_opt)
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(WasmStructuredRender {
            inner: out.rendered,
        })
    }

    /// Decodes an animated GIF, APNG, or WebP and renders all frames with temporal stabilization,
    /// optionally reporting progress `[0, 1]` via `on_progress`, configuring line height, and
    /// supplying a custom character `whitelist` (overrides `preset` and allows block glyphs when non-empty).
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
        on_progress: Option<js_sys::Function>,
        line_height_mode: Option<String>,
        line_height_px: Option<f32>,
        whitelist: Option<String>,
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
            line_height_mode,
            line_height_px,
            whitelist,
        )
        .map_err(|e| JsValue::from_str(&e))?;
        let mut js_cb = |p: f32| {
            if let Some(ref f) = on_progress {
                let _ = f.call1(&JsValue::NULL, &JsValue::from_f64(p as f64));
            }
        };
        let cb_opt: Option<&mut dyn FnMut(f32)> = if on_progress.is_some() {
            Some(&mut js_cb)
        } else {
            None
        };
        let inner = self
            .engine
            .render_animation_bytes_with_progress(
                anim_bytes,
                &cfg,
                temporal_threshold,
                loop_anim,
                fps_override,
                cb_opt,
            )
            .map_err(|e| JsValue::from_str(&e))?;
        Ok(WasmAnimation { inner })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_cfg(preset: &str, whitelist: Option<String>) -> EngineRenderConfig {
        build_engine_config(
            64,
            12.0,
            72.0,
            5,
            0.0,
            false,
            false,
            preset,
            "mono",
            "compensated",
            false,
            1.0,
            0.35,
            0.25,
            0.06,
            0.25,
            false,
            "CustomFont",
            Some(7),
            None,
            None,
            whitelist,
        )
        .expect("valid config")
    }

    #[test]
    fn whitelist_overrides_preset_and_enables_block_elements() {
        let default_cfg = make_cfg("ascii", None);
        assert_eq!(default_cfg.preset.as_deref(), Some("ascii"));
        assert_eq!(default_cfg.whitelist, None);
        assert!(!default_cfg.allow_blocks);

        let empty_wl_cfg = make_cfg("ascii", Some(String::new()));
        assert_eq!(empty_wl_cfg.preset.as_deref(), Some("ascii"));
        assert_eq!(empty_wl_cfg.whitelist, None);
        assert!(!empty_wl_cfg.allow_blocks);

        let binary_cfg = make_cfg("ascii", Some("01 ".to_string()));
        assert_eq!(binary_cfg.preset, None);
        assert_eq!(binary_cfg.whitelist.as_deref(), Some("01 "));
        assert!(binary_cfg.allow_blocks);

        let block_cfg = make_cfg("ascii", Some("█▓▒░ ".to_string()));
        assert_eq!(block_cfg.preset, None);
        assert_eq!(block_cfg.whitelist.as_deref(), Some("█▓▒░ "));
        assert!(block_cfg.allow_blocks);
    }
}
