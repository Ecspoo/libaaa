use crate::animation::{
    decode_animation_frames, format_animated_html, AnimationFrame, TemporalStats, TemporalTracker,
};
use crate::color::ColorMode;
use crate::decode::decode_image_bytes;
use crate::font::{
    extract_font_face, FontLoadOptions, FontManager, FontVariation, LineHeightMode,
};
use std::borrow::Cow;
use crate::generator::{
    render_mono_frame_body, render_mono_html_with_progress, render_mono_structured_with_progress,
    render_mono_text_with_progress, render_proportional_frame_body,
    render_proportional_html_with_progress, render_proportional_structured_with_progress,
    render_proportional_text_with_progress, LayoutMode, ProportionalRenderStats, RenderOptions,
    StructuredRender,
};
use crate::matcher::{
    CharacterMatcher, LibraryInfo, ProportionalLibraryInfo, ProportionalMatcher,
};
use crate::preset::{resolve_preset, DEFAULT_BLOCK_BLACKLIST};
use crate::shaping::DEFAULT_KERN_THRESHOLD_PX;
use image::DynamicImage;
use std::sync::{Arc, Mutex};

const MAX_CACHE_ENTRIES: usize = 4;

/// Full rendering configuration consumed by `Engine::render` and `Engine::render_bytes`.
#[derive(Debug, Clone)]
pub struct EngineRenderConfig {
    pub size_pt: f32,
    pub dpi: f32,
    pub layout: LayoutMode,
    pub line_height_mode: LineHeightMode,
    /// Optional explicit line height in pixels overriding the font's automatic line metrics.
    pub line_height_px: Option<f32>,
    pub kern_threshold: f32,
    pub preset: Option<String>,
    pub whitelist: Option<String>,
    pub blacklist: Option<String>,
    pub allow_blocks: bool,
    pub html: bool,
    pub embed_font: bool,
    pub font_name: String,
    pub render: RenderOptions,
}

impl Default for EngineRenderConfig {
    fn default() -> Self {
        Self {
            size_pt: 12.0,
            dpi: 96.0,
            layout: LayoutMode::Mono,
            line_height_mode: LineHeightMode::Hhea,
            line_height_px: None,
            kern_threshold: DEFAULT_KERN_THRESHOLD_PX,
            preset: Some("ascii".to_string()),
            whitelist: None,
            blacklist: None,
            allow_blocks: false,
            html: false,
            embed_font: true,
            font_name: "CustomFont".to_string(),
            render: RenderOptions::default(),
        }
    }
}

/// Indexed library diagnostics returned alongside rendered output.
#[derive(Debug, Clone)]
pub enum LibraryMetrics {
    Mono(LibraryInfo),
    Proportional(ProportionalLibraryInfo),
}

/// Complete output of a single `Engine::render` invocation.
#[derive(Debug, Clone)]
pub struct RenderOutput {
    pub content: String,
    pub library: LibraryMetrics,
    pub proportional_stats: Option<ProportionalRenderStats>,
    pub cache_hit: bool,
}

/// Complete output of a structured rendering pass (plain text + UTF-16 color runs).
#[derive(Debug, Clone)]
pub struct StructuredRenderOutput {
    pub rendered: StructuredRender,
    pub library: LibraryMetrics,
    pub proportional_stats: Option<ProportionalRenderStats>,
    pub cache_hit: bool,
}

/// Complete output of an animated GIF render pass.
#[derive(Debug, Clone)]
pub struct AnimationOutput {
    pub frames: Vec<AnimationFrame>,
    /// Populated with a self-contained animated HTML document when `cfg.html == true`.
    pub html_document: Option<String>,
    pub library: LibraryMetrics,
    pub temporal: TemporalStats,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct CacheKey {
    layout: LayoutMode,
    size_pt_bits: u32,
    dpi_bits: u32,
    line_height_mode: LineHeightMode,
    line_height_px_bits: Option<u32>,
    variations: Vec<([u8; 4], u32)>,
    whitelist: Option<String>,
    blacklist: Option<String>,
}

enum CachedLibrary {
    Mono {
        matcher: CharacterMatcher,
        info: LibraryInfo,
    },
    Proportional {
        matcher: ProportionalMatcher,
        info: ProportionalLibraryInfo,
    },
}

/// High-level, thread-safe rendering facade shared by CLI, WASM, Python, and C FFI frontends.
///
/// Maintains a bounded LRU cache of immutable `Arc`-wrapped glyph libraries so repeated and
/// concurrent `render()` calls run lock-free after cache lookup.
pub struct Engine {
    font_data: Arc<[u8]>,
    face_index: u32,
    manager: FontManager,
    cache: Mutex<Vec<(CacheKey, Arc<CachedLibrary>)>>,
}

impl Engine {
    /// Creates an engine loading face `0` with default variation coordinates.
    pub fn new(font_data: Vec<u8>) -> Result<Self, String> {
        Self::with_options(font_data, FontLoadOptions::default())
    }

    /// Creates an engine loading a specific `face_index` (for TTC/OTC collections) and optional
    /// OpenType variation coordinates (for variable fonts).
    pub fn with_options(font_data: Vec<u8>, options: FontLoadOptions) -> Result<Self, String> {
        let shared: Arc<[u8]> = Arc::from(font_data);
        let manager = FontManager::from_arc(Arc::clone(&shared), &options)
            .map_err(|e| format!("failed to parse font: {}", e))?;
        Ok(Self {
            font_data: shared,
            face_index: options.face_index,
            manager,
            cache: Mutex::new(Vec::with_capacity(MAX_CACHE_ENTRIES)),
        })
    }

    /// Returns the active face index inside a TTC/OTC collection (`0` for standalone fonts).
    pub fn face_index(&self) -> u32 {
        self.face_index
    }

    /// Updates active OpenType variation coordinates in-place without reloading font bytes.
    /// Cached glyph libraries remain keyed by canonical variation coordinates so switching back
    /// to a previously rendered weight hits the LRU cache directly.
    pub fn set_variations(&mut self, variations: Vec<FontVariation>) -> Result<(), String> {
        self.manager.set_variations(&variations)
    }

    pub fn is_monospace(&self) -> bool {
        self.manager.is_monospace()
    }

    pub fn font_manager(&self) -> &FontManager {
        &self.manager
    }

    fn embeddable_font_bytes(&self, embed: bool) -> Cow<'_, [u8]> {
        if embed && self.font_data.starts_with(b"ttcf") {
            if let Ok(extracted) = extract_font_face(&self.font_data, self.face_index) {
                return Cow::Owned(extracted);
            }
        }
        Cow::Borrowed(&self.font_data)
    }

    /// Decodes an image from memory (using content-based format detection and EXIF orientation)
    /// and renders it using `cfg`.
    pub fn render_bytes(
        &self,
        image_bytes: &[u8],
        cfg: &EngineRenderConfig,
    ) -> Result<RenderOutput, String> {
        self.render_bytes_with_progress(image_bytes, cfg, None)
    }

    /// Decodes an image from memory and renders it while reporting real progress in `[0.0, 1.0]`.
    pub fn render_bytes_with_progress(
        &self,
        image_bytes: &[u8],
        cfg: &EngineRenderConfig,
        mut on_progress: Option<&mut dyn FnMut(f32)>,
    ) -> Result<RenderOutput, String> {
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(0.0);
        }
        let img = decode_image_bytes(image_bytes)?;
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(0.04);
        }
        self.render_with_progress(&img, cfg, on_progress)
    }

    /// Renders a decoded image using `cfg`, reusing a cached immutable glyph library when available.
    pub fn render(
        &self,
        img: &DynamicImage,
        cfg: &EngineRenderConfig,
    ) -> Result<RenderOutput, String> {
        self.render_with_progress(img, cfg, None)
    }

    /// Renders a decoded image while reporting real progress in `[0.0, 1.0]`.
    pub fn render_with_progress(
        &self,
        img: &DynamicImage,
        cfg: &EngineRenderConfig,
        mut on_progress: Option<&mut dyn FnMut(f32)>,
    ) -> Result<RenderOutput, String> {
        let (cached, cache_hit) = self.get_or_build_library(cfg)?;
        let base_p = if cache_hit { 0.06f32 } else { 0.18f32 };
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(base_p);
        }
        let render_opts = effective_render_options(cfg);
        let span = 1.0 - base_p;

        let has_cb = on_progress.is_some();
        let mut mapped_cb = |row_p: f32| {
            if let Some(cb) = on_progress.as_deref_mut() {
                cb((base_p + span * row_p).clamp(0.0, 1.0));
            }
        };
        let row_progress: Option<&mut dyn FnMut(f32)> = if has_cb {
            Some(&mut mapped_cb)
        } else {
            None
        };

        match cached.as_ref() {
            CachedLibrary::Mono { matcher, info } => {
                let content = if cfg.html {
                    let embed_bytes = self.embeddable_font_bytes(cfg.embed_font);
                    render_mono_html_with_progress(
                        matcher,
                        info.cell_width,
                        info.cell_height,
                        &embed_bytes,
                        img,
                        &render_opts,
                        &cfg.font_name,
                        cfg.embed_font,
                        cfg.size_pt,
                        row_progress,
                    )
                } else {
                    render_mono_text_with_progress(
                        matcher,
                        info.cell_width,
                        info.cell_height,
                        img,
                        &render_opts,
                        row_progress,
                    )
                };
                Ok(RenderOutput {
                    content,
                    library: LibraryMetrics::Mono(info.clone()),
                    proportional_stats: None,
                    cache_hit,
                })
            }
            CachedLibrary::Proportional { matcher, info } => {
                let (content, stats) = if cfg.html {
                    let embed_bytes = self.embeddable_font_bytes(cfg.embed_font);
                    render_proportional_html_with_progress(
                        matcher,
                        &embed_bytes,
                        img,
                        &render_opts,
                        &cfg.font_name,
                        cfg.embed_font,
                        cfg.size_pt,
                        row_progress,
                    )
                } else {
                    render_proportional_text_with_progress(matcher, img, &render_opts, row_progress)
                };
                Ok(RenderOutput {
                    content,
                    library: LibraryMetrics::Proportional(info.clone()),
                    proportional_stats: Some(stats),
                    cache_hit,
                })
            }
        }
    }

    /// Decodes an image from memory and renders structured plain text + UTF-16 color runs
    /// while reporting real progress in `[0.0, 1.0]`.
    pub fn render_bytes_structured_with_progress(
        &self,
        image_bytes: &[u8],
        cfg: &EngineRenderConfig,
        mut on_progress: Option<&mut dyn FnMut(f32)>,
    ) -> Result<StructuredRenderOutput, String> {
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(0.0);
        }
        let img = decode_image_bytes(image_bytes)?;
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(0.04);
        }
        self.render_structured_with_progress(&img, cfg, on_progress)
    }

    /// Renders a decoded image into structured plain text + UTF-16 color runs while reporting
    /// real progress in `[0.0, 1.0]`.
    pub fn render_structured_with_progress(
        &self,
        img: &DynamicImage,
        cfg: &EngineRenderConfig,
        mut on_progress: Option<&mut dyn FnMut(f32)>,
    ) -> Result<StructuredRenderOutput, String> {
        let (cached, cache_hit) = self.get_or_build_library(cfg)?;
        let base_p = if cache_hit { 0.06f32 } else { 0.18f32 };
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(base_p);
        }
        let render_opts = effective_render_options(cfg);
        let span = 1.0 - base_p;

        let has_cb = on_progress.is_some();
        let mut mapped_cb = |row_p: f32| {
            if let Some(cb) = on_progress.as_deref_mut() {
                cb((base_p + span * row_p).clamp(0.0, 1.0));
            }
        };
        let row_progress: Option<&mut dyn FnMut(f32)> = if has_cb {
            Some(&mut mapped_cb)
        } else {
            None
        };

        match cached.as_ref() {
            CachedLibrary::Mono { matcher, info } => {
                let rendered = render_mono_structured_with_progress(
                    matcher,
                    info.cell_width,
                    info.cell_height,
                    img,
                    &render_opts,
                    row_progress,
                );
                Ok(StructuredRenderOutput {
                    rendered,
                    library: LibraryMetrics::Mono(info.clone()),
                    proportional_stats: None,
                    cache_hit,
                })
            }
            CachedLibrary::Proportional { matcher, info } => {
                let (rendered, stats) =
                    render_proportional_structured_with_progress(matcher, img, &render_opts, row_progress);
                Ok(StructuredRenderOutput {
                    rendered,
                    library: LibraryMetrics::Proportional(info.clone()),
                    proportional_stats: Some(stats),
                    cache_hit,
                })
            }
        }
    }

    /// Renders a single animation/video frame using optional temporal stabilization.
    /// When `cfg.html == true`, `content` contains the inner `<pre>` HTML body for this frame.
    pub fn render_frame(
        &self,
        img: &DynamicImage,
        cfg: &EngineRenderConfig,
        temporal: Option<&mut TemporalTracker>,
        temporal_threshold: f32,
    ) -> Result<RenderOutput, String> {
        let (cached, cache_hit) = self.get_or_build_library(cfg)?;
        let render_opts = effective_render_options(cfg);

        match cached.as_ref() {
            CachedLibrary::Mono { matcher, info } => {
                let content = render_mono_frame_body(
                    matcher,
                    info.cell_width,
                    info.cell_height,
                    img,
                    &render_opts,
                    cfg.html,
                    temporal,
                    temporal_threshold,
                    None,
                );
                Ok(RenderOutput {
                    content,
                    library: LibraryMetrics::Mono(info.clone()),
                    proportional_stats: None,
                    cache_hit,
                })
            }
            CachedLibrary::Proportional { matcher, info } => {
                let (content, stats) = render_proportional_frame_body(
                    matcher,
                    img,
                    &render_opts,
                    cfg.html,
                    temporal,
                    temporal_threshold,
                    None,
                );
                Ok(RenderOutput {
                    content,
                    library: LibraryMetrics::Proportional(info.clone()),
                    proportional_stats: Some(stats),
                    cache_hit,
                })
            }
        }
    }

    /// Decodes an animated GIF, APNG, or WebP and renders all frames with temporal anti-flicker stabilization.
    pub fn render_animation_bytes(
        &self,
        anim_bytes: &[u8],
        cfg: &EngineRenderConfig,
        temporal_threshold: f32,
        loop_anim: bool,
        fps_override: Option<f32>,
    ) -> Result<AnimationOutput, String> {
        self.render_animation_bytes_with_progress(
            anim_bytes,
            cfg,
            temporal_threshold,
            loop_anim,
            fps_override,
            None,
        )
    }

    /// Decodes an animated GIF, APNG, or WebP and renders all frames while reporting real progress in `[0.0, 1.0]`.
    pub fn render_animation_bytes_with_progress(
        &self,
        anim_bytes: &[u8],
        cfg: &EngineRenderConfig,
        temporal_threshold: f32,
        loop_anim: bool,
        fps_override: Option<f32>,
        mut on_progress: Option<&mut dyn FnMut(f32)>,
    ) -> Result<AnimationOutput, String> {
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(0.0);
        }
        let decoded = decode_animation_frames(anim_bytes)?;
        let (cached, _) = self.get_or_build_library(cfg)?;
        let base_p = 0.05f32;
        if let Some(cb) = on_progress.as_deref_mut() {
            cb(base_p);
        }
        let render_opts = effective_render_options(cfg);
        let override_delay_ms = fps_override
            .filter(|f| f.is_finite() && *f > 0.0)
            .map(|f| (1000.0 / f).round().clamp(10.0, 10_000.0) as u32);

        let mut tracker = TemporalTracker::new();
        let total_frames = decoded.len().max(1) as f32;
        let mut frames = Vec::with_capacity(decoded.len());

        let library = match cached.as_ref() {
            CachedLibrary::Mono { matcher, info } => {
                for (f_idx, (img, delay_ms)) in decoded.iter().enumerate() {
                    let has_cb = on_progress.is_some();
                    let mut frame_cb = |row_p: f32| {
                        if let Some(cb) = on_progress.as_deref_mut() {
                            let overall =
                                base_p + (1.0 - base_p) * ((f_idx as f32 + row_p) / total_frames);
                            cb(overall.clamp(0.0, 1.0));
                        }
                    };
                    let body = render_mono_frame_body(
                        matcher,
                        info.cell_width,
                        info.cell_height,
                        img,
                        &render_opts,
                        cfg.html,
                        Some(&mut tracker),
                        temporal_threshold,
                        if has_cb { Some(&mut frame_cb) } else { None },
                    );
                    frames.push(AnimationFrame {
                        body,
                        delay_ms: override_delay_ms.unwrap_or(*delay_ms),
                    });
                }
                LibraryMetrics::Mono(info.clone())
            }
            CachedLibrary::Proportional { matcher, info } => {
                for (f_idx, (img, delay_ms)) in decoded.iter().enumerate() {
                    let has_cb = on_progress.is_some();
                    let mut frame_cb = |row_p: f32| {
                        if let Some(cb) = on_progress.as_deref_mut() {
                            let overall =
                                base_p + (1.0 - base_p) * ((f_idx as f32 + row_p) / total_frames);
                            cb(overall.clamp(0.0, 1.0));
                        }
                    };
                    let (body, _) = render_proportional_frame_body(
                        matcher,
                        img,
                        &render_opts,
                        cfg.html,
                        Some(&mut tracker),
                        temporal_threshold,
                        if has_cb { Some(&mut frame_cb) } else { None },
                    );
                    frames.push(AnimationFrame {
                        body,
                        delay_ms: override_delay_ms.unwrap_or(*delay_ms),
                    });
                }
                LibraryMetrics::Proportional(info.clone())
            }
        };

        let html_document = if cfg.html {
            let embed_bytes = self.embeddable_font_bytes(cfg.embed_font);
            Some(format_animated_html(
                &frames,
                &embed_bytes,
                &cfg.font_name,
                cfg.embed_font,
                cfg.size_pt,
                render_opts.invert,
                cfg.layout,
                loop_anim,
            ))
        } else {
            None
        };

        Ok(AnimationOutput {
            frames,
            html_document,
            library,
            temporal: tracker.stats,
        })
    }

    /// Alias for `render_animation_bytes` kept for backwards compatibility.
    pub fn render_gif_bytes(
        &self,
        gif_bytes: &[u8],
        cfg: &EngineRenderConfig,
        temporal_threshold: f32,
        loop_anim: bool,
        fps_override: Option<f32>,
    ) -> Result<AnimationOutput, String> {
        self.render_animation_bytes(gif_bytes, cfg, temporal_threshold, loop_anim, fps_override)
    }

    fn get_or_build_library(
        &self,
        cfg: &EngineRenderConfig,
    ) -> Result<(Arc<CachedLibrary>, bool), String> {
        if cfg.render.cols == 0 {
            return Err("cols must be > 0".to_string());
        }

        let line_height_px = match cfg.line_height_px {
            Some(lh) if !lh.is_finite() || lh <= 0.0 => {
                return Err(format!("invalid line_height_px: {}", lh));
            }
            other => other,
        };

        let (whitelist, blacklist) = resolve_filters(cfg)?;
        let key = CacheKey {
            layout: cfg.layout,
            size_pt_bits: cfg.size_pt.to_bits(),
            dpi_bits: cfg.dpi.to_bits(),
            line_height_mode: cfg.line_height_mode,
            line_height_px_bits: line_height_px.map(f32::to_bits),
            variations: self.manager.canonical_variations().to_vec(),
            whitelist: whitelist.clone(),
            blacklist: blacklist.clone(),
        };

        let cached_opt = {
            let mut guard = self
                .cache
                .lock()
                .map_err(|_| "internal engine cache lock poisoned".to_string())?;
            if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
                let entry = guard.remove(pos);
                let lib = Arc::clone(&entry.1);
                guard.push(entry);
                Some(lib)
            } else {
                None
            }
        };

        match cached_opt {
            Some(lib) => Ok((lib, true)),
            None => {
                let glyphs = self.manager.rasterize_with_line_height(
                    cfg.size_pt,
                    cfg.dpi,
                    whitelist.as_deref(),
                    blacklist.as_deref(),
                    cfg.line_height_mode,
                    line_height_px,
                )?;
                let px = cfg.size_pt * (cfg.dpi / 72.0);
                let line_metrics = self.manager.resolve_line_metrics_exact(
                    px,
                    cfg.line_height_mode,
                    line_height_px,
                )?;

                let built = Arc::new(match cfg.layout {
                    LayoutMode::Mono => {
                        let mut matcher = CharacterMatcher::new((8, 16));
                        let mut info = matcher.load_library(glyphs, None, None)?;
                        matcher.set_exact_cell_height(line_metrics.exact_line_height_px);
                        info.exact_cell_height = line_metrics.exact_line_height_px;
                        CachedLibrary::Mono { matcher, info }
                    }
                    LayoutMode::Proportional => {
                        let mut matcher = ProportionalMatcher::new();
                        let mut info = matcher.load_library_for_face(
                            &self.font_data,
                            self.face_index,
                            glyphs,
                            cfg.size_pt,
                            cfg.dpi,
                            None,
                            None,
                        )?;
                        matcher.set_exact_cell_height(line_metrics.exact_line_height_px);
                        info.exact_cell_height = line_metrics.exact_line_height_px;
                        CachedLibrary::Proportional { matcher, info }
                    }
                });

                let mut guard = self
                    .cache
                    .lock()
                    .map_err(|_| "internal engine cache lock poisoned".to_string())?;
                if let Some(pos) = guard.iter().position(|(k, _)| k == &key) {
                    guard.remove(pos);
                } else if guard.len() >= MAX_CACHE_ENTRIES {
                    guard.remove(0);
                }
                guard.push((key, Arc::clone(&built)));
                Ok((built, false))
            }
        }
    }
}

fn effective_render_options(cfg: &EngineRenderConfig) -> RenderOptions {
    let mut render_opts = cfg.render.clone();
    if cfg.kern_threshold.is_finite() && cfg.kern_threshold >= 0.0 {
        render_opts.kern_threshold = cfg.kern_threshold;
    }
    render_opts
}

/// Parses a line-height calculation mode name (`"hhea"`, `"typo"` / `"auto"`, or `"win"`).
pub fn parse_line_height_mode(name: &str) -> Result<LineHeightMode, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "" | "hhea" => Ok(LineHeightMode::Hhea),
        "typo" | "auto" | "os2" | "os/2" => Ok(LineHeightMode::Typo),
        "win" | "windows" => Ok(LineHeightMode::Win),
        other => Err(format!(
            "unknown line height mode '{}': expected 'hhea', 'typo'/'auto', or 'win'",
            other
        )),
    }
}

/// Parses a layout mode name (`"mono"` or `"proportional"`).
pub fn parse_layout_mode(name: &str) -> Result<LayoutMode, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "mono" | "monospace" => Ok(LayoutMode::Mono),
        "proportional" | "prop" => Ok(LayoutMode::Proportional),
        other => Err(format!(
            "unknown layout mode '{}': expected 'mono' or 'proportional'",
            other
        )),
    }
}

/// Parses a color mode name (`"compensated"`, `"constant"`, or `"original"`).
pub fn parse_color_mode(name: &str) -> Result<ColorMode, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "compensated" => Ok(ColorMode::Compensated),
        "constant" | "constant_value" => Ok(ColorMode::ConstantValue),
        "original" => Ok(ColorMode::Original),
        other => Err(format!(
            "unknown color mode '{}': expected 'compensated', 'constant', or 'original'",
            other
        )),
    }
}

fn resolve_filters(cfg: &EngineRenderConfig) -> Result<(Option<String>, Option<String>), String> {
    let has_preset = cfg
        .preset
        .as_deref()
        .is_some_and(|p| !p.is_empty() && !p.eq_ignore_ascii_case("all"));
    let has_whitelist = cfg.whitelist.as_deref().is_some_and(|w| !w.is_empty());

    if has_preset && has_whitelist {
        return Err("cannot specify both preset and whitelist simultaneously".to_string());
    }

    let whitelist = if has_preset {
        let p = cfg.preset.as_deref().unwrap_or("");
        match resolve_preset(p) {
            Some(chars) => Some(chars),
            None => return Err(format!("unknown preset '{}'", p)),
        }
    } else {
        cfg.whitelist.clone()
    };

    let mut blacklist = cfg.blacklist.clone().unwrap_or_default();
    if !cfg.allow_blocks {
        blacklist.push_str(DEFAULT_BLOCK_BLACKLIST);
    }
    let blacklist_opt = if blacklist.is_empty() {
        None
    } else {
        Some(blacklist)
    };
    Ok((whitelist, blacklist_opt))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_layout_and_color_modes() {
        assert_eq!(parse_layout_mode("mono").unwrap(), LayoutMode::Mono);
        assert_eq!(
            parse_layout_mode("proportional").unwrap(),
            LayoutMode::Proportional
        );
        assert!(parse_layout_mode("invalid").is_err());

        assert_eq!(
            parse_color_mode("compensated").unwrap(),
            ColorMode::Compensated
        );
        assert_eq!(
            parse_color_mode("constant").unwrap(),
            ColorMode::ConstantValue
        );
        assert_eq!(parse_color_mode("original").unwrap(), ColorMode::Original);
        assert!(parse_color_mode("invalid").is_err());
    }

    #[test]
    fn rejects_simultaneous_preset_and_whitelist() {
        let cfg = EngineRenderConfig {
            preset: Some("ascii".to_string()),
            whitelist: Some("abc".to_string()),
            ..Default::default()
        };
        assert!(resolve_filters(&cfg).is_err());
    }

    #[test]
    fn engine_cache_hits_and_supports_concurrent_rendering() {
        let candidate_fonts = [
            "C:\\Windows\\Fonts\\arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ];
        let font_bytes = match candidate_fonts.iter().find_map(|p| std::fs::read(p).ok()) {
            Some(bytes) => bytes,
            None => return, // Skip if no system font is available in CI container
        };

        let engine = Arc::new(Engine::new(font_bytes).unwrap());
        let img = Arc::new(DynamicImage::ImageRgb8(image::ImageBuffer::from_pixel(
            32,
            32,
            image::Rgb([180, 120, 90]),
        )));
        let cfg = EngineRenderConfig {
            layout: LayoutMode::Proportional,
            preset: Some("simple".to_string()),
            render: RenderOptions {
                cols: 12,
                top_k: 3,
                temp: 0.0,
                seed: Some(7),
                ..Default::default()
            },
            ..Default::default()
        };

        let first = engine.render(&img, &cfg).unwrap();
        assert!(!first.cache_hit);
        assert!(!first.content.is_empty());

        let second = engine.render(&img, &cfg).unwrap();
        assert!(second.cache_hit);
        assert_eq!(first.content, second.content);

        // Verify lock-free concurrent rendering across multiple threads
        let handles: Vec<_> = (0..3)
            .map(|_| {
                let eng = Arc::clone(&engine);
                let im = Arc::clone(&img);
                let c = cfg.clone();
                std::thread::spawn(move || eng.render(&im, &c).unwrap())
            })
            .collect();
        for h in handles {
            let out = h.join().unwrap();
            assert!(out.cache_hit);
            assert_eq!(out.content, first.content);
        }
    }

    #[test]
    fn gif_animation_reuses_static_cells_and_exports_html() {
        let candidate_fonts = [
            "C:\\Windows\\Fonts\\consola.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
        ];
        let font_bytes = match candidate_fonts.iter().find_map(|p| std::fs::read(p).ok()) {
            Some(bytes) => bytes,
            None => return,
        };

        let mut gif_bytes = Vec::new();
        {
            let mut enc = image::codecs::gif::GifEncoder::new(&mut gif_bytes);
            let frame_a = image::RgbaImage::from_pixel(24, 24, image::Rgba([140, 140, 140, 255]));
            let frame_b = frame_a.clone();
            enc.encode_frame(image::Frame::from_parts(
                frame_a,
                0,
                0,
                image::Delay::from_numer_denom_ms(80, 1),
            ))
            .unwrap();
            enc.encode_frame(image::Frame::from_parts(
                frame_b,
                0,
                0,
                image::Delay::from_numer_denom_ms(80, 1),
            ))
            .unwrap();
        }

        let engine = Engine::new(font_bytes).unwrap();
        let cfg = EngineRenderConfig {
            preset: Some("simple".to_string()),
            html: true,
            embed_font: false,
            render: RenderOptions {
                cols: 12,
                temp: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let out = engine
            .render_gif_bytes(&gif_bytes, &cfg, 0.03, true, None)
            .unwrap();
        assert_eq!(out.frames.len(), 2);
        // Second identical frame should reuse 100% of cells -> overall reuse ratio == 50%
        assert!(out.temporal.reused_units > 0);
        assert!((out.temporal.reuse_ratio() - 0.5).abs() < 1e-4);
        let html = out.html_document.unwrap();
        assert!(html.contains("const frames = ["));
        assert!(html.contains("const delays = [80,80];"));

        let out_fps = engine
            .render_gif_bytes(&gif_bytes, &cfg, 0.03, true, Some(20.0))
            .unwrap();
        assert!(out_fps
            .html_document
            .unwrap()
            .contains("const delays = [50,50];"));
    }

    #[test]
    fn parses_line_height_modes() {
        assert_eq!(parse_line_height_mode("").unwrap(), LineHeightMode::Hhea);
        assert_eq!(parse_line_height_mode("hhea").unwrap(), LineHeightMode::Hhea);
        assert_eq!(parse_line_height_mode("typo").unwrap(), LineHeightMode::Typo);
        assert_eq!(parse_line_height_mode("auto").unwrap(), LineHeightMode::Typo);
        assert_eq!(parse_line_height_mode("OS/2").unwrap(), LineHeightMode::Typo);
        assert_eq!(parse_line_height_mode("win").unwrap(), LineHeightMode::Win);
        assert_eq!(parse_line_height_mode("windows").unwrap(), LineHeightMode::Win);
        assert!(parse_line_height_mode("unknown").is_err());
    }

    #[test]
    fn line_height_mode_and_override_update_rows_and_isolate_cache() {
        let font_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../web/fonts/Inter-Regular.ttf");
        let font_bytes = std::fs::read(&font_path).expect("bundled Inter-Regular.ttf");

        let engine = Engine::new(font_bytes).unwrap();
        let img = DynamicImage::ImageRgb8(image::ImageBuffer::from_pixel(
            64,
            64,
            image::Rgb([160, 160, 160]),
        ));

        let base_cfg = EngineRenderConfig {
            size_pt: 12.0,
            dpi: 72.0,
            layout: LayoutMode::Proportional,
            line_height_mode: LineHeightMode::Hhea,
            line_height_px: None,
            preset: Some("simple".to_string()),
            render: RenderOptions {
                cols: 30,
                temp: 0.0,
                seed: Some(7),
                ..Default::default()
            },
            ..Default::default()
        };

        let out_hhea = engine
            .render_structured_with_progress(&img, &base_cfg, None)
            .unwrap();
        assert!(!out_hhea.cache_hit);
        assert!(
            (out_hhea.rendered.cell_height_px - 14.52).abs() < 0.05,
            "expected Inter 12px hhea line height ~14.52, got {}",
            out_hhea.rendered.cell_height_px
        );

        // Repeating identical config hits cache
        let out_hhea_2 = engine
            .render_structured_with_progress(&img, &base_cfg, None)
            .unwrap();
        assert!(out_hhea_2.cache_hit);

        // Switching to Typo or Win must isolate cache (separate CacheKey)
        let typo_cfg = EngineRenderConfig {
            line_height_mode: LineHeightMode::Typo,
            ..base_cfg.clone()
        };
        let out_typo = engine
            .render_structured_with_progress(&img, &typo_cfg, None)
            .unwrap();
        assert!(!out_typo.cache_hit);

        let win_cfg = EngineRenderConfig {
            line_height_mode: LineHeightMode::Win,
            ..base_cfg.clone()
        };
        let out_win = engine
            .render_structured_with_progress(&img, &win_cfg, None)
            .unwrap();
        assert!(!out_win.cache_hit);

        // Explicit tight vs loose line_height_px changes cell_height_px, row count, and cache key
        let tight_cfg = EngineRenderConfig {
            line_height_px: Some(10.0),
            ..base_cfg.clone()
        };
        let out_tight = engine
            .render_structured_with_progress(&img, &tight_cfg, None)
            .unwrap();
        assert!(!out_tight.cache_hit);
        assert!((out_tight.rendered.cell_height_px - 10.0).abs() < 1e-4);

        let loose_cfg = EngineRenderConfig {
            line_height_px: Some(20.0),
            ..base_cfg.clone()
        };
        let out_loose = engine
            .render_structured_with_progress(&img, &loose_cfg, None)
            .unwrap();
        assert!(!out_loose.cache_hit);
        assert!((out_loose.rendered.cell_height_px - 20.0).abs() < 1e-4);
        assert!(
            out_tight.rendered.rows > out_loose.rendered.rows,
            "tighter line height ({} rows) must produce more rows than looser ({} rows)",
            out_tight.rendered.rows,
            out_loose.rendered.rows
        );

        // Invalid line_height_px must error cleanly
        let bad_cfg = EngineRenderConfig {
            line_height_px: Some(-5.0),
            ..base_cfg
        };
        assert!(engine
            .render_structured_with_progress(&img, &bad_cfg, None)
            .is_err());
    }

    #[test]
    fn engine_supports_ttc_face_selection_and_extracted_face_roundtrip() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../web/fonts");
        let inter = std::fs::read(dir.join("Inter-Regular.ttf")).expect("Inter");
        let jb = std::fs::read(dir.join("JetBrainsMono-Regular.ttf")).expect("JetBrains Mono");
        let ttc = crate::font::tests::build_synthetic_ttc(&[&inter, &jb]);

        let img = DynamicImage::ImageRgb8(image::ImageBuffer::from_pixel(
            48,
            48,
            image::Rgb([150, 150, 150]),
        ));

        let eng0 = Engine::with_options(
            ttc.clone(),
            FontLoadOptions {
                face_index: 0,
                variations: vec![],
            },
        )
        .unwrap();
        let eng1 = Engine::with_options(
            ttc.clone(),
            FontLoadOptions {
                face_index: 1,
                variations: vec![],
            },
        )
        .unwrap();
        assert!(!eng0.is_monospace());
        assert!(eng1.is_monospace());

        // Static font with non-empty variations silently ignores them and shares cache
        let mut eng_static_var = Engine::with_options(
            inter,
            FontLoadOptions {
                face_index: 0,
                variations: vec![FontVariation::new(*b"wght", 700.0)],
            },
        )
        .unwrap();
        let cfg_prop = EngineRenderConfig {
            layout: LayoutMode::Proportional,
            preset: Some("simple".to_string()),
            render: RenderOptions {
                cols: 16,
                temp: 0.0,
                seed: Some(7),
                ..Default::default()
            },
            ..Default::default()
        };
        let r1 = eng_static_var.render(&img, &cfg_prop).unwrap();
        assert!(!r1.cache_hit);
        eng_static_var.set_variations(vec![]).unwrap();
        let r2 = eng_static_var.render(&img, &cfg_prop).unwrap();
        assert!(r2.cache_hit);

        // Extracted face 1 from TTC renders identically via Engine::new
        let extracted_jb = extract_font_face(&ttc, 1).unwrap();
        let eng_ext = Engine::new(extracted_jb).unwrap();
        let cfg_mono = EngineRenderConfig {
            layout: LayoutMode::Mono,
            preset: Some("simple".to_string()),
            render: RenderOptions {
                cols: 16,
                temp: 0.0,
                seed: Some(7),
                ..Default::default()
            },
            ..Default::default()
        };
        let out_ttc = eng1.render(&img, &cfg_mono).unwrap();
        let out_ext = eng_ext.render(&img, &cfg_mono).unwrap();
        assert_eq!(out_ttc.content, out_ext.content);
    }

    #[test]
    fn engine_variable_font_set_variations_isolates_and_reuses_cache() {
        let candidates = [
            "C:\\Windows\\Fonts\\bahnschrift.ttf",
            "C:\\Windows\\Fonts\\CascadiaMono.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Variable.ttf",
        ];
        let Some(font_bytes) = candidates.iter().find_map(|p| std::fs::read(p).ok()) else {
            return;
        };

        let img = DynamicImage::ImageRgb8(image::ImageBuffer::from_pixel(
            48,
            48,
            image::Rgb([130, 130, 130]),
        ));
        let cfg = EngineRenderConfig {
            layout: LayoutMode::Proportional,
            preset: Some("ascii".to_string()),
            render: RenderOptions {
                cols: 20,
                temp: 0.0,
                seed: Some(42),
                ..Default::default()
            },
            ..Default::default()
        };

        let mut engine = Engine::with_options(
            font_bytes,
            FontLoadOptions {
                face_index: 0,
                variations: vec![FontVariation::new(*b"wght", 300.0)],
            },
        )
        .unwrap();

        let out_300 = engine.render(&img, &cfg).unwrap();
        assert!(!out_300.cache_hit);

        engine
            .set_variations(vec![FontVariation::new(*b"wght", 700.0)])
            .unwrap();
        let out_700 = engine.render(&img, &cfg).unwrap();
        assert!(!out_700.cache_hit);

        // Switching back to 300 hits LRU cache directly
        engine
            .set_variations(vec![FontVariation::new(*b"wght", 300.0)])
            .unwrap();
        let out_300_cached = engine.render(&img, &cfg).unwrap();
        assert!(out_300_cached.cache_hit);
        assert_eq!(out_300.content, out_300_cached.content);

        // Max density of wght=700 library must be strictly higher than wght=300
        let max_d = |m: &LibraryMetrics| match m {
            LibraryMetrics::Mono(i) => i.max_density,
            LibraryMetrics::Proportional(i) => i.max_density,
        };
        assert!(
            max_d(&out_700.library) > max_d(&out_300.library),
            "expected wght=700 max_density ({}) > wght=300 ({})",
            max_d(&out_700.library),
            max_d(&out_300.library)
        );
    }

    #[test]
    fn mono_aspect_ratio_uses_exact_advance_width_and_line_height() {
        let font_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../web/fonts/JetBrainsMono-Regular.ttf");
        let font_bytes = std::fs::read(&font_path).expect("bundled JetBrainsMono-Regular.ttf");

        let engine = Engine::new(font_bytes).unwrap();
        let exact_metrics = engine
            .font_manager()
            .resolve_line_metrics_exact(12.0, LineHeightMode::Hhea, None)
            .unwrap();

        let img = DynamicImage::ImageRgb8(image::ImageBuffer::from_pixel(
            256,
            256,
            image::Rgb([128, 128, 128]),
        ));
        let cfg = EngineRenderConfig {
            size_pt: 12.0,
            dpi: 72.0,
            layout: LayoutMode::Mono,
            line_height_mode: LineHeightMode::Hhea,
            line_height_px: None,
            preset: Some("ascii".to_string()),
            render: RenderOptions {
                cols: 64,
                temp: 0.0,
                seed: Some(7),
                ..Default::default()
            },
            ..Default::default()
        };

        let out = engine
            .render_structured_with_progress(&img, &cfg, None)
            .unwrap();

        let LibraryMetrics::Mono(info) = out.library else {
            panic!("expected Mono library metrics");
        };

        // JetBrains Mono at 12px has advance_width = 7.20px (ceiled bitmap cell_width = 8px)
        assert_eq!(info.cell_width, 8);
        assert!(
            (info.advance_width - 7.2).abs() < 0.05,
            "expected advance_width ~7.2, got {}",
            info.advance_width
        );
        assert!(
            (info.exact_cell_height - exact_metrics.exact_line_height_px).abs() < 1e-4,
            "expected exact_cell_height {}, got {}",
            exact_metrics.exact_line_height_px,
            info.exact_cell_height
        );

        let expected_rows =
            (64.0 * info.advance_width / info.exact_cell_height).round() as u32;
        let old_ceiled_rows =
            (64.0 * info.cell_width as f32 / info.cell_height as f32).round() as u32;
        assert_eq!(out.rendered.rows, expected_rows);
        assert!(
            out.rendered.rows < old_ceiled_rows,
            "exact mono rows ({}) should be fewer than old ceiled rows ({})",
            out.rendered.rows,
            old_ceiled_rows
        );

        let expected_width = 64.0 * info.advance_width;
        assert!(
            (out.rendered.target_width_px - expected_width).abs() < 0.1,
            "expected target_width_px ~{}, got {}",
            expected_width,
            out.rendered.target_width_px
        );
        assert!(
            (out.rendered.cell_height_px - info.exact_cell_height).abs() < 1e-4,
            "expected cell_height_px {}, got {}",
            info.exact_cell_height,
            out.rendered.cell_height_px
        );

        // Resulting rendered aspect ratio on a square image must stay within 2% of 1:1
        let rendered_aspect =
            (out.rendered.rows as f32 * out.rendered.cell_height_px) / out.rendered.target_width_px;
        assert!(
            (rendered_aspect - 1.0).abs() < 0.02,
            "expected rendered aspect ~1.0, got {}",
            rendered_aspect
        );
    }

    #[test]
    fn custom_whitelist_restricts_output_and_allows_blocks_when_enabled() {
        let font_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../web/fonts/JetBrainsMono-Regular.ttf");
        let font_bytes = std::fs::read(&font_path).expect("bundled JetBrainsMono-Regular.ttf");
        let engine = Engine::new(font_bytes).unwrap();

        // Gradient image covering dark, midtone, and highlight luminance
        let img = DynamicImage::ImageRgb8(image::ImageBuffer::from_fn(64, 64, |x, _| {
            let v = (x * 4).min(255) as u8;
            image::Rgb([v, v, v])
        }));

        let bin_cfg = EngineRenderConfig {
            size_pt: 12.0,
            dpi: 72.0,
            layout: LayoutMode::Mono,
            preset: None,
            whitelist: Some("01 ".to_string()),
            allow_blocks: true,
            render: RenderOptions {
                cols: 32,
                temp: 0.0,
                seed: Some(7),
                ..Default::default()
            },
            ..Default::default()
        };
        let out_bin = engine
            .render_structured_with_progress(&img, &bin_cfg, None)
            .unwrap();
        assert!(!out_bin.cache_hit);
        assert!(!out_bin.rendered.text.is_empty());
        assert!(
            out_bin
                .rendered
                .text
                .chars()
                .all(|c| matches!(c, '0' | '1' | ' ' | '\n')),
            "binary whitelist output contained unexpected char: {:?}",
            out_bin.rendered.text
        );

        let block_cfg = EngineRenderConfig {
            whitelist: Some("█▓▒░ ".to_string()),
            allow_blocks: true,
            ..bin_cfg
        };
        let out_blk = engine
            .render_structured_with_progress(&img, &block_cfg, None)
            .unwrap();
        assert!(!out_blk.cache_hit);
        assert!(out_blk
            .rendered
            .text
            .chars()
            .all(|c| matches!(c, '█' | '▓' | '▒' | '░' | ' ' | '\n')));
        assert!(
            out_blk
                .rendered
                .text
                .chars()
                .any(|c| matches!(c, '█' | '▓' | '▒' | '░')),
            "expected block elements to survive DEFAULT_BLOCK_BLACKLIST when allow_blocks=true"
        );
    }
}
