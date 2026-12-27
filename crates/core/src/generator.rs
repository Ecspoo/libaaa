use crate::animation::TemporalTracker;
use crate::color::{apply_color_mode, linear_to_srgb, srgb_to_linear, ColorMode};
use crate::matcher::{CharacterMatcher, ProportionalMatcher};
use crate::shaping::DEFAULT_KERN_THRESHOLD_PX;
use base64::{engine::general_purpose, Engine as _};
use image::{imageops::FilterType, DynamicImage, GenericImageView, GrayImage, RgbImage};
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::borrow::Cow;
use std::fmt::Write as _;

/// Layout mode controlling how glyphs are arranged across each row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LayoutMode {
    /// Strict fixed-column monospace grid (default).
    #[default]
    Mono,
    /// Variable-width proportional typesetting with area-weighted 1D DP,
    /// floating-point cursor tracking, and OpenType kerning/ligature fallback avoidance.
    Proportional,
}

/// Configuration options controlling ASCII art generation.
#[derive(Debug, Clone)]
pub struct RenderOptions {
    pub cols: u32,
    pub top_k: usize,
    pub temp: f32,
    pub use_color: bool,
    pub color_mode: ColorMode,
    pub invert: bool,
    pub gamma: f32,
    /// Unsharp mask strength applied to the matching luma image (0.0 disables).
    pub sharpen: f32,
    /// Error diffusion dithering strength (0.0 disables, ~0.2-0.4 recommended).
    pub dither: f32,
    /// Distance penalty discouraging identical adjacent characters (0.0 disables).
    pub repeat_penalty: f32,
    /// Kerning pixel threshold for fallback avoidance in proportional mode.
    pub kern_threshold: f32,
    pub seed: Option<u64>,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            cols: 80,
            top_k: 5,
            temp: 0.1,
            use_color: false,
            color_mode: ColorMode::Compensated,
            invert: false,
            gamma: 1.0,
            sharpen: 0.35,
            dither: 0.25,
            repeat_penalty: 0.06,
            kern_threshold: DEFAULT_KERN_THRESHOLD_PX,
            seed: None,
        }
    }
}

struct RenderedCell {
    ch: char,
    r: u8,
    g: u8,
    b: u8,
}

/// A contiguous run of characters sharing the same RGB color, indexed by UTF-16 code units
/// (directly compatible with JavaScript strings and Figma `TextNode.setRangeFills(start, end, ...)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ColorRun {
    /// Inclusive UTF-16 code-unit start offset into `StructuredRender::text`.
    pub utf16_start: u32,
    /// Exclusive UTF-16 code-unit end offset into `StructuredRender::text`.
    pub utf16_end: u32,
    pub r: u8,
    pub g: u8,
    pub b: u8,
}

/// Structured rendering output separating plain text from merged UTF-16 RGB color runs,
/// designed for native rich-text consumers (such as Figma `TextNode`s and canvas/editor UIs).
#[derive(Debug, Clone, Default)]
pub struct StructuredRender {
    /// Plain newline-joined text (no trailing newline), matching the UTF-16 offsets in `runs`.
    pub text: String,
    /// Merged contiguous color runs (empty when `use_color == false`).
    pub runs: Vec<ColorRun>,
    /// Number of rendered text rows.
    pub rows: u32,
    /// Total rendered glyph count excluding newlines.
    pub char_count: u32,
    /// Target row width in pixels (`cols * advance_width` for mono, `target_width_px` for proportional).
    pub target_width_px: f32,
    /// Exact floating-point line height in pixels at the requested font size and DPI.
    pub cell_height_px: f32,
}

/// Diagnostics reported after a proportional rendering pass.
#[derive(Debug, Clone, Default)]
pub struct ProportionalRenderStats {
    pub rows: usize,
    pub total_chars: usize,
    pub target_width_px: f32,
    pub min_row_width_px: f32,
    pub max_row_width_px: f32,
    pub kern_fallbacks: usize,
}

fn resolve_mono_layout_metrics(
    matcher: &CharacterMatcher,
    cell_width: u32,
    cell_height: u32,
) -> (f32, f32) {
    let eff_w = if cell_width == matcher.cell_width
        && matcher.advance_width.is_finite()
        && matcher.advance_width > 0.0
    {
        matcher.advance_width
    } else {
        cell_width as f32
    };
    let eff_h = if cell_height == matcher.cell_height
        && matcher.exact_cell_height.is_finite()
        && matcher.exact_cell_height > 0.0
    {
        matcher.exact_cell_height
    } else {
        cell_height as f32
    };
    (eff_w, eff_h)
}

fn resolve_proportional_line_height(matcher: &ProportionalMatcher) -> f32 {
    if matcher.exact_cell_height.is_finite() && matcher.exact_cell_height > 0.0 {
        matcher.exact_cell_height
    } else {
        matcher.cell_height as f32
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_mono_structured_with_progress(
    matcher: &CharacterMatcher,
    cell_width: u32,
    cell_height: u32,
    img: &DynamicImage,
    opts: &RenderOptions,
    on_progress: Option<&mut dyn FnMut(f32)>,
) -> StructuredRender {
    let grid = render_mono_grid(
        matcher,
        cell_width,
        cell_height,
        img,
        opts,
        None,
        0.0,
        on_progress,
    );
    let (eff_w, eff_h) = resolve_mono_layout_metrics(matcher, cell_width, cell_height);
    format_structured(&grid, opts.use_color, opts.cols as f32 * eff_w, eff_h)
}

pub(crate) fn render_proportional_structured_with_progress(
    matcher: &ProportionalMatcher,
    img: &DynamicImage,
    opts: &RenderOptions,
    on_progress: Option<&mut dyn FnMut(f32)>,
) -> (StructuredRender, ProportionalRenderStats) {
    let (grid, stats) = render_proportional_grid(matcher, img, opts, None, 0.0, on_progress);
    let structured = format_structured(
        &grid,
        opts.use_color,
        stats.target_width_px,
        resolve_proportional_line_height(matcher),
    );
    (structured, stats)
}

/// Renders monospace pure-text or ANSI TrueColor output from a borrowed `CharacterMatcher`.
pub fn render_mono_text(
    matcher: &CharacterMatcher,
    cell_width: u32,
    cell_height: u32,
    img: &DynamicImage,
    opts: &RenderOptions,
) -> String {
    render_mono_text_with_progress(matcher, cell_width, cell_height, img, opts, None)
}

pub(crate) fn render_mono_text_with_progress(
    matcher: &CharacterMatcher,
    cell_width: u32,
    cell_height: u32,
    img: &DynamicImage,
    opts: &RenderOptions,
    on_progress: Option<&mut dyn FnMut(f32)>,
) -> String {
    let grid = render_mono_grid(
        matcher,
        cell_width,
        cell_height,
        img,
        opts,
        None,
        0.0,
        on_progress,
    );
    format_text(&grid, opts.use_color)
}

/// Renders monospace inner frame body (plain/ANSI text, or inner `<pre>` HTML markup when `html == true`),
/// optionally leveraging `temporal` to prevent character flicker on static cells.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_mono_frame_body(
    matcher: &CharacterMatcher,
    cell_width: u32,
    cell_height: u32,
    img: &DynamicImage,
    opts: &RenderOptions,
    html: bool,
    temporal: Option<&mut TemporalTracker>,
    temporal_threshold: f32,
    on_progress: Option<&mut dyn FnMut(f32)>,
) -> String {
    let grid = render_mono_grid(
        matcher,
        cell_width,
        cell_height,
        img,
        opts,
        temporal,
        temporal_threshold,
        on_progress,
    );
    if html {
        format_html_body(&grid, opts.use_color)
    } else {
        format_text(&grid, opts.use_color)
    }
}

/// Renders monospace HTML output from a borrowed `CharacterMatcher` and font slice.
#[allow(clippy::too_many_arguments)]
pub fn render_mono_html(
    matcher: &CharacterMatcher,
    cell_width: u32,
    cell_height: u32,
    font_data: &[u8],
    img: &DynamicImage,
    opts: &RenderOptions,
    font_family: &str,
    embed: bool,
    font_size_pt: f32,
) -> String {
    render_mono_html_with_progress(
        matcher,
        cell_width,
        cell_height,
        font_data,
        img,
        opts,
        font_family,
        embed,
        font_size_pt,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_mono_html_with_progress(
    matcher: &CharacterMatcher,
    cell_width: u32,
    cell_height: u32,
    font_data: &[u8],
    img: &DynamicImage,
    opts: &RenderOptions,
    font_family: &str,
    embed: bool,
    font_size_pt: f32,
    on_progress: Option<&mut dyn FnMut(f32)>,
) -> String {
    let grid = render_mono_grid(
        matcher,
        cell_width,
        cell_height,
        img,
        opts,
        None,
        0.0,
        on_progress,
    );
    format_html(
        &grid,
        opts,
        font_data,
        font_family,
        embed,
        font_size_pt,
        "monospace",
    )
}

/// Renders proportional pure-text or ANSI TrueColor output from a borrowed `ProportionalMatcher`.
pub fn render_proportional_text(
    matcher: &ProportionalMatcher,
    img: &DynamicImage,
    opts: &RenderOptions,
) -> (String, ProportionalRenderStats) {
    render_proportional_text_with_progress(matcher, img, opts, None)
}

pub(crate) fn render_proportional_text_with_progress(
    matcher: &ProportionalMatcher,
    img: &DynamicImage,
    opts: &RenderOptions,
    on_progress: Option<&mut dyn FnMut(f32)>,
) -> (String, ProportionalRenderStats) {
    let (grid, stats) = render_proportional_grid(matcher, img, opts, None, 0.0, on_progress);
    (format_text(&grid, opts.use_color), stats)
}

/// Renders proportional inner frame body (plain/ANSI text, or inner `<pre>` HTML markup when `html == true`),
/// optionally reusing unchanged rows via `temporal` to prevent flicker and speed up animation.
pub(crate) fn render_proportional_frame_body(
    matcher: &ProportionalMatcher,
    img: &DynamicImage,
    opts: &RenderOptions,
    html: bool,
    temporal: Option<&mut TemporalTracker>,
    temporal_threshold: f32,
    on_progress: Option<&mut dyn FnMut(f32)>,
) -> (String, ProportionalRenderStats) {
    let (grid, stats) =
        render_proportional_grid(matcher, img, opts, temporal, temporal_threshold, on_progress);
    let body = if html {
        format_html_body(&grid, opts.use_color)
    } else {
        format_text(&grid, opts.use_color)
    };
    (body, stats)
}

/// Renders proportional HTML output from a borrowed `ProportionalMatcher` and font slice.
pub fn render_proportional_html(
    matcher: &ProportionalMatcher,
    font_data: &[u8],
    img: &DynamicImage,
    opts: &RenderOptions,
    font_family: &str,
    embed: bool,
    font_size_pt: f32,
) -> (String, ProportionalRenderStats) {
    render_proportional_html_with_progress(
        matcher,
        font_data,
        img,
        opts,
        font_family,
        embed,
        font_size_pt,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn render_proportional_html_with_progress(
    matcher: &ProportionalMatcher,
    font_data: &[u8],
    img: &DynamicImage,
    opts: &RenderOptions,
    font_family: &str,
    embed: bool,
    font_size_pt: f32,
    on_progress: Option<&mut dyn FnMut(f32)>,
) -> (String, ProportionalRenderStats) {
    let (grid, stats) = render_proportional_grid(matcher, img, opts, None, 0.0, on_progress);
    let html = format_html(
        &grid,
        opts,
        font_data,
        font_family,
        embed,
        font_size_pt,
        "sans-serif",
    );
    (html, stats)
}

pub struct Generator {
    pub matcher: CharacterMatcher,
    pub cell_width: u32,
    pub cell_height: u32,
    pub font_data: Vec<u8>,
}

impl Generator {
    pub fn new(
        matcher: CharacterMatcher,
        cell_width: u32,
        cell_height: u32,
        font_data: Vec<u8>,
    ) -> Self {
        let resolved_w = if cell_width > 0 {
            cell_width
        } else {
            matcher.cell_width
        };
        let resolved_h = if cell_height > 0 {
            cell_height
        } else {
            matcher.cell_height
        };
        Self {
            matcher,
            cell_width: resolved_w,
            cell_height: resolved_h,
            font_data,
        }
    }

    /// Generates pure-text ASCII art, with optional ANSI 24-bit TrueColor escape codes.
    pub fn generate(
        &self,
        img: &DynamicImage,
        cols: u32,
        top_k: usize,
        temp: f32,
        use_color: bool,
    ) -> String {
        let opts = RenderOptions {
            cols,
            top_k,
            temp,
            use_color,
            ..Default::default()
        };
        self.generate_with_options(img, &opts)
    }

    /// Generates pure-text or ANSI 24-bit TrueColor ASCII art using full `RenderOptions`.
    pub fn generate_with_options(&self, img: &DynamicImage, opts: &RenderOptions) -> String {
        render_mono_text(&self.matcher, self.cell_width, self.cell_height, img, opts)
    }

    /// Generates self-contained HTML file with optional inline CSS colors and embedded font.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_html(
        &self,
        img: &DynamicImage,
        cols: u32,
        top_k: usize,
        temp: f32,
        font_family: &str,
        embed: bool,
        use_color: bool,
        font_size_pt: f32,
    ) -> String {
        let opts = RenderOptions {
            cols,
            top_k,
            temp,
            use_color,
            ..Default::default()
        };
        self.generate_html_with_options(img, &opts, font_family, embed, font_size_pt)
    }

    /// Generates HTML art using full `RenderOptions`.
    pub fn generate_html_with_options(
        &self,
        img: &DynamicImage,
        opts: &RenderOptions,
        font_family: &str,
        embed: bool,
        font_size_pt: f32,
    ) -> String {
        render_mono_html(
            &self.matcher,
            self.cell_width,
            self.cell_height,
            &self.font_data,
            img,
            opts,
            font_family,
            embed,
            font_size_pt,
        )
    }
}

/// Variable-width proportional generator using area-weighted 1D DP row optimization,
/// floating-point advance tracking, Two-Stage raster re-ranking, and OpenType kerning/ligature
/// fallback avoidance.
pub struct ProportionalGenerator {
    pub matcher: ProportionalMatcher,
    pub font_data: Vec<u8>,
}

impl ProportionalGenerator {
    pub fn new(matcher: ProportionalMatcher, font_data: Vec<u8>) -> Self {
        Self { matcher, font_data }
    }

    pub fn generate_with_options(
        &self,
        img: &DynamicImage,
        opts: &RenderOptions,
    ) -> (String, ProportionalRenderStats) {
        render_proportional_text(&self.matcher, img, opts)
    }

    pub fn generate_html_with_options(
        &self,
        img: &DynamicImage,
        opts: &RenderOptions,
        font_family: &str,
        embed: bool,
        font_size_pt: f32,
    ) -> (String, ProportionalRenderStats) {
        render_proportional_html(
            &self.matcher,
            &self.font_data,
            img,
            opts,
            font_family,
            embed,
            font_size_pt,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn render_mono_grid(
    matcher: &CharacterMatcher,
    cell_width: u32,
    cell_height: u32,
    img: &DynamicImage,
    opts: &RenderOptions,
    mut temporal: Option<&mut TemporalTracker>,
    temporal_threshold: f32,
    mut on_progress: Option<&mut dyn FnMut(f32)>,
) -> Vec<Vec<RenderedCell>> {
    let (img_width, img_height) = img.dimensions();
    if opts.cols == 0 || img_width == 0 || img_height == 0 || cell_width == 0 || cell_height == 0 {
        return Vec::new();
    }

    let (eff_w, eff_h) = resolve_mono_layout_metrics(matcher, cell_width, cell_height);
    let cell_aspect = eff_w / eff_h;
    let img_aspect = img_height as f32 / img_width as f32;
    let rows = (opts.cols as f32 * img_aspect * cell_aspect)
        .round()
        .max(1.0) as u32;

    let (grid_w, grid_h) = matcher.extractor.grid_size();
    let total_w = opts.cols * grid_w;
    let total_h = rows * grid_h;
    let source_img = flatten_alpha_if_needed(img, opts.invert);
    let filter = if total_w > img_width || total_h > img_height {
        FilterType::Triangle
    } else {
        FilterType::Lanczos3
    };
    let resized_img = source_img.resize_exact(total_w, total_h, filter);

    let mut luma_img = resized_img.to_luma8();
    preprocess_matching_luma(&mut luma_img, opts.invert, opts.gamma, opts.sharpen);
    let luma_raw = luma_img.as_raw();
    let luma_stride = total_w as usize;

    let rgb_img = if opts.use_color {
        Some(resized_img.to_rgb8())
    } else {
        None
    };

    let mut rng = match opts.seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::from_entropy(),
    };

    let cols_usize = opts.cols as usize;
    let rows_usize = rows as usize;
    let dither = sanitize_nonneg(opts.dither).min(1.0);
    let repeat_penalty = sanitize_nonneg(opts.repeat_penalty);
    let t_thresh = sanitize_nonneg(temporal_threshold);

    let can_reuse_prev = temporal.as_ref().is_some_and(|t| {
        t_thresh > 1e-5
            && t.luma_w == total_w
            && t.luma_h == total_h
            && t.mono_cols == cols_usize
            && t.mono_rows == rows_usize
            && t.prev_luma.len() == luma_raw.len()
            && t.prev_mono_cells.len() == rows_usize * cols_usize
    });

    let mut err_buf = vec![0.0f32; rows_usize * cols_usize];
    let mut grid: Vec<Vec<RenderedCell>> = Vec::with_capacity(rows_usize);
    let mut next_mono_cells = if temporal.is_some() {
        Vec::with_capacity(rows_usize * cols_usize)
    } else {
        Vec::new()
    };

    if !can_reuse_prev {
        if let Some(ref mut tr) = temporal {
            tr.luma_w = total_w;
            tr.luma_h = total_h;
            tr.prev_luma.clear();
            tr.prev_luma.extend_from_slice(luma_raw);
        }
    }

    for y in 0..rows_usize {
        let mut row_cells: Vec<RenderedCell> = Vec::with_capacity(cols_usize);
        let base_y = y * grid_h as usize;

        for x in 0..cols_usize {
            let base_x = x * grid_w as usize;
            let cell_idx = y * cols_usize + x;

            let mut reused = None;
            if can_reuse_prev {
                if let Some(ref mut tr) = temporal {
                    tr.stats.total_units += 1;
                    let mad = region_luma_mad(
                        luma_raw,
                        &tr.prev_luma,
                        luma_stride,
                        base_x,
                        base_y,
                        grid_w as usize,
                        grid_h as usize,
                    );
                    if mad < t_thresh {
                        tr.stats.reused_units += 1;
                        reused = Some(tr.prev_mono_cells[cell_idx]);
                    } else {
                        // Only update reference luma when this cell actually re-renders
                        copy_luma_region(
                            &mut tr.prev_luma,
                            luma_raw,
                            luma_stride,
                            base_x,
                            base_y,
                            grid_w as usize,
                            grid_h as usize,
                        );
                    }
                }
            } else if let Some(ref mut tr) = temporal {
                tr.stats.total_units += 1;
            }

            let (best_char, norm_density, tile_mean_luma) = if let Some((ch, nd)) = reused {
                (ch, nd, nd)
            } else {
                let luma_bias = err_buf[cell_idx].clamp(-0.35, 0.35);

                let sig = matcher.extractor.extract_from_strided(
                    luma_raw,
                    luma_stride,
                    base_x,
                    base_y,
                    grid_w,
                    grid_h,
                    luma_bias,
                );

                let mut neighbors = [' '; 2];
                let mut n_len = 0usize;
                if x > 0 {
                    neighbors[n_len] = row_cells[x - 1].ch;
                    n_len += 1;
                }
                if y > 0 {
                    neighbors[n_len] = grid[y - 1][x].ch;
                    n_len += 1;
                }

                let matched = matcher.find_match_refined(
                    &sig,
                    opts.top_k,
                    opts.temp,
                    &neighbors[..n_len],
                    repeat_penalty,
                    &mut rng,
                );

                match matched {
                    Some(m) => (m.character, m.normalized_density, sig.raw_density),
                    None => (' ', 0.0, sig.raw_density),
                }
            };

            if temporal.is_some() {
                next_mono_cells.push((best_char, norm_density));
            }

            if dither > 1e-4 {
                let residual = (tile_mean_luma - norm_density) * dither;
                if x + 1 < cols_usize {
                    err_buf[y * cols_usize + (x + 1)] += residual * (7.0 / 16.0);
                }
                if y + 1 < rows_usize {
                    let next_row = (y + 1) * cols_usize;
                    if x > 0 {
                        err_buf[next_row + (x - 1)] += residual * (3.0 / 16.0);
                    }
                    err_buf[next_row + x] += residual * (5.0 / 16.0);
                    if x + 1 < cols_usize {
                        err_buf[next_row + (x + 1)] += residual * (1.0 / 16.0);
                    }
                }
            }

            let (r, g, b) = if let Some(ref rgb) = rgb_img {
                let (avg_r, avg_g, avg_b) =
                    sample_tile_linear_rgb(rgb, base_x as u32, base_y as u32, grid_w, grid_h);
                apply_color_mode(
                    avg_r,
                    avg_g,
                    avg_b,
                    norm_density,
                    opts.color_mode,
                    opts.invert,
                )
            } else {
                (255, 255, 255)
            };

            row_cells.push(RenderedCell {
                ch: best_char,
                r,
                g,
                b,
            });
        }
        grid.push(row_cells);
        if let Some(cb) = on_progress.as_deref_mut() {
            cb((y + 1) as f32 / rows_usize as f32);
        }
    }

    if let Some(tr) = temporal {
        tr.mono_cols = cols_usize;
        tr.mono_rows = rows_usize;
        tr.prev_mono_cells = next_mono_cells;
    }

    grid
}

fn render_proportional_grid(
    matcher: &ProportionalMatcher,
    img: &DynamicImage,
    opts: &RenderOptions,
    mut temporal: Option<&mut TemporalTracker>,
    temporal_threshold: f32,
    mut on_progress: Option<&mut dyn FnMut(f32)>,
) -> (Vec<Vec<RenderedCell>>, ProportionalRenderStats) {
    let (img_width, img_height) = img.dimensions();
    if opts.cols == 0
        || img_width == 0
        || img_height == 0
        || matcher.cell_height == 0
        || matcher.buckets.is_empty()
    {
        return (Vec::new(), ProportionalRenderStats::default());
    }

    let cell_h = matcher.cell_height;
    let eff_cell_h = resolve_proportional_line_height(matcher);
    let target_width_px = (opts.cols as f32 * matcher.avg_advance_width)
        .round()
        .max(matcher.min_advance_width.ceil().max(1.0));
    let target_w_u32 = target_width_px as u32;

    let img_aspect = img_height as f32 / img_width as f32;
    let rows = ((target_width_px * img_aspect) / eff_cell_h)
        .round()
        .max(1.0) as u32;

    let total_h = rows * cell_h;
    let source_img = flatten_alpha_if_needed(img, opts.invert);
    let filter = if target_w_u32 > img_width || total_h > img_height {
        FilterType::Triangle
    } else {
        FilterType::Lanczos3
    };
    let resized_img = source_img.resize_exact(target_w_u32, total_h, filter);
    let mut luma_img = resized_img.to_luma8();
    preprocess_matching_luma(&mut luma_img, opts.invert, opts.gamma, opts.sharpen);
    let luma_raw = luma_img.as_raw();
    let luma_stride = target_w_u32 as usize;

    let rgb_img = if opts.use_color {
        Some(resized_img.to_rgb8())
    } else {
        None
    };

    let mut rng = match opts.seed {
        Some(seed) => StdRng::seed_from_u64(seed),
        None => StdRng::from_entropy(),
    };

    let dither = sanitize_nonneg(opts.dither).min(1.0);
    let repeat_penalty = sanitize_nonneg(opts.repeat_penalty);
    let t_thresh = sanitize_nonneg(temporal_threshold);

    let can_reuse_prev = temporal.as_ref().is_some_and(|t| {
        t_thresh > 1e-5
            && t.luma_w == target_w_u32
            && t.luma_h == total_h
            && t.prop_rows == rows as usize
            && t.prev_luma.len() == luma_raw.len()
            && t.prev_prop_rows.len() == rows as usize
    });

    let mut grid = Vec::with_capacity(rows as usize);
    let mut above_row: Vec<(f32, f32, char)> = Vec::new();
    let mut row_luma_bias = vec![0.0f32; luma_stride];
    let mut next_row_bias = vec![0.0f32; luma_stride];
    let mut next_prop_rows = if temporal.is_some() {
        Vec::with_capacity(rows as usize)
    } else {
        Vec::new()
    };

    if !can_reuse_prev {
        if let Some(ref mut tr) = temporal {
            tr.luma_w = target_w_u32;
            tr.luma_h = total_h;
            tr.prev_luma.clear();
            tr.prev_luma.extend_from_slice(luma_raw);
        }
    }

    let prop_block_w = matcher.avg_advance_width.round().max(4.0) as usize;
    let mut total_chars = 0usize;
    let mut min_row_w = f32::INFINITY;
    let mut max_row_w = 0.0f32;
    let mut kern_fallbacks = 0usize;

    for y in 0..rows {
        let base_y = (y * cell_h) as usize;
        let row_idx = y as usize;

        let mut reused_row = None;
        if can_reuse_prev {
            if let Some(ref mut tr) = temporal {
                tr.stats.total_units += 1;
                let changed = row_exceeds_block_luma_mad(
                    luma_raw,
                    &tr.prev_luma,
                    luma_stride,
                    base_y,
                    cell_h as usize,
                    prop_block_w,
                    t_thresh,
                );
                if !changed {
                    tr.stats.reused_units += 1;
                    reused_row = Some(tr.prev_prop_rows[row_idx].clone());
                } else {
                    // Only update reference luma for rows that actually re-render
                    copy_luma_region(
                        &mut tr.prev_luma,
                        luma_raw,
                        luma_stride,
                        0,
                        base_y,
                        luma_stride,
                        cell_h as usize,
                    );
                }
            }
        } else if let Some(ref mut tr) = temporal {
            tr.stats.total_units += 1;
        }

        let row_tuples: Vec<(char, f32, f32, f32)> = if let Some(prev) = reused_row {
            prev
        } else {
            let steps = matcher.solve_row_dp(
                luma_raw,
                luma_stride,
                base_y,
                target_w_u32,
                target_width_px,
                &above_row,
                &row_luma_bias,
                opts.top_k,
                opts.temp,
                repeat_penalty,
                Some(opts.kern_threshold),
                &mut rng,
            );
            for s in &steps {
                if s.used_kern_fallback {
                    kern_fallbacks += 1;
                }
            }
            steps
                .into_iter()
                .map(|s| (s.character, s.normalized_density, s.start_x, s.actual_advance))
                .collect()
        };

        next_row_bias.fill(0.0);
        let mut cur_row_intervals = Vec::with_capacity(row_tuples.len());
        let mut row_cells = Vec::with_capacity(row_tuples.len());
        let mut row_end_x = 0.0f32;

        for &(character, normalized_density, start_x, actual_advance) in &row_tuples {
            let x0 = start_x.floor().clamp(0.0, (target_w_u32 - 1) as f32) as u32;
            let x1 = (start_x + actual_advance)
                .ceil()
                .clamp((x0 + 1) as f32, target_w_u32 as f32) as u32;
            let span_w = (x1 - x0).max(1);

            if dither > 1e-4 {
                let mut luma_sum = 0.0f32;
                let mut count = 0u32;
                for ty in 0..cell_h as usize {
                    let off = (base_y + ty) * luma_stride;
                    for px in x0 as usize..x1 as usize {
                        luma_sum += luma_raw[off + px] as f32 / 255.0;
                        count += 1;
                    }
                }
                let mean_luma = (luma_sum / count.max(1) as f32 + row_luma_bias[x0 as usize])
                    .clamp(0.0, 1.0);
                let residual =
                    ((mean_luma - normalized_density) * dither * 0.5).clamp(-0.25, 0.25);
                next_row_bias[x0 as usize..x1 as usize].fill(residual);
            }

            let (r, g, b) = if let Some(ref rgb) = rgb_img {
                let (avg_r, avg_g, avg_b) =
                    sample_tile_linear_rgb(rgb, x0, base_y as u32, span_w, cell_h);
                apply_color_mode(
                    avg_r,
                    avg_g,
                    avg_b,
                    normalized_density,
                    opts.color_mode,
                    opts.invert,
                )
            } else {
                (255, 255, 255)
            };

            row_cells.push(RenderedCell {
                ch: character,
                r,
                g,
                b,
            });
            let end_x = start_x + actual_advance;
            cur_row_intervals.push((start_x, end_x, character));
            row_end_x = end_x;
            total_chars += 1;
        }

        if temporal.is_some() {
            next_prop_rows.push(row_tuples);
        }

        std::mem::swap(&mut row_luma_bias, &mut next_row_bias);
        above_row = cur_row_intervals;
        min_row_w = min_row_w.min(row_end_x);
        max_row_w = max_row_w.max(row_end_x);
        grid.push(row_cells);
        if let Some(cb) = on_progress.as_deref_mut() {
            cb((y + 1) as f32 / rows as f32);
        }
    }

    if let Some(tr) = temporal {
        tr.prop_rows = rows as usize;
        tr.prev_prop_rows = next_prop_rows;
    }

    if !min_row_w.is_finite() {
        min_row_w = 0.0;
    }

    let stats = ProportionalRenderStats {
        rows: grid.len(),
        total_chars,
        target_width_px,
        min_row_width_px: min_row_w,
        max_row_width_px: max_row_w,
        kern_fallbacks,
    };

    (grid, stats)
}

/// Composites images carrying an alpha channel onto the active canvas background
/// (`#000` normally, `#fff` when `invert == true`) before resizing. This prevents transparent
/// pixels with uninitialized/garbage RGB values from rendering as bright glyphs or bleeding halos.
fn flatten_alpha_if_needed(img: &DynamicImage, invert: bool) -> Cow<'_, DynamicImage> {
    if !img.color().has_alpha() {
        return Cow::Borrowed(img);
    }
    let bg: u32 = if invert { 255 } else { 0 };
    let rgba = img.to_rgba8();
    let (w, h) = rgba.dimensions();
    let mut out = RgbImage::new(w, h);
    for (dst, src) in out.pixels_mut().zip(rgba.pixels()) {
        let a = src.0[3] as u32;
        if a == 255 {
            dst.0 = [src.0[0], src.0[1], src.0[2]];
        } else if a == 0 {
            let b = bg as u8;
            dst.0 = [b, b, b];
        } else {
            let inv_a = 255 - a;
            dst.0 = [
                ((src.0[0] as u32 * a + bg * inv_a + 127) / 255) as u8,
                ((src.0[1] as u32 * a + bg * inv_a + 127) / 255) as u8,
                ((src.0[2] as u32 * a + bg * inv_a + 127) / 255) as u8,
            ];
        }
    }
    Cow::Owned(DynamicImage::ImageRgb8(out))
}

fn region_luma_mad(
    cur: &[u8],
    prev: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
) -> f32 {
    if w == 0 || h == 0 {
        return 0.0;
    }
    let mut sum = 0u64;
    for dy in 0..h {
        let off = (y0 + dy) * stride + x0;
        let c_row = &cur[off..off + w];
        let p_row = &prev[off..off + w];
        for i in 0..w {
            sum += (c_row[i] as i32 - p_row[i] as i32).unsigned_abs() as u64;
        }
    }
    sum as f32 / ((w * h) as f32 * 255.0)
}

/// Checks whether any cell-sized horizontal block across a proportional row changed by at least
/// `threshold`, preventing localized moving objects from being diluted by wide static margins.
fn row_exceeds_block_luma_mad(
    cur: &[u8],
    prev: &[u8],
    stride: usize,
    y0: usize,
    h: usize,
    block_w: usize,
    threshold: f32,
) -> bool {
    if stride == 0 || h == 0 {
        return false;
    }
    let step = block_w.max(1);
    let mut x = 0usize;
    while x < stride {
        let w = step.min(stride - x);
        if region_luma_mad(cur, prev, stride, x, y0, w, h) >= threshold {
            return true;
        }
        x += w;
    }
    false
}

fn copy_luma_region(
    dst: &mut [u8],
    src: &[u8],
    stride: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
) {
    for dy in 0..h {
        let off = (y0 + dy) * stride + x0;
        dst[off..off + w].copy_from_slice(&src[off..off + w]);
    }
}

fn preprocess_matching_luma(img: &mut GrayImage, invert: bool, gamma: f32, sharpen: f32) {
    let gamma = sanitize_gamma(gamma);
    let apply_gamma = (gamma - 1.0).abs() > 1e-4;
    if invert || apply_gamma {
        for p in img.pixels_mut() {
            let mut luma = p.0[0];
            if invert {
                luma = 255 - luma;
            }
            if apply_gamma {
                let f = (luma as f32 / 255.0).powf(gamma);
                luma = (f * 255.0).round().clamp(0.0, 255.0) as u8;
            }
            p.0[0] = luma;
        }
    }

    let amount = sanitize_nonneg(sharpen).min(2.0);
    if amount <= 1e-4 || img.width() < 3 || img.height() < 3 {
        return;
    }

    let w = img.width() as usize;
    let h = img.height() as usize;
    let src = img.as_raw().to_vec();
    let dst = img.as_mut();

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let idx = y * w + x;
            let blur = (src[(y - 1) * w + (x - 1)] as f32
                + 2.0 * src[(y - 1) * w + x] as f32
                + src[(y - 1) * w + (x + 1)] as f32
                + 2.0 * src[y * w + (x - 1)] as f32
                + 4.0 * src[idx] as f32
                + 2.0 * src[y * w + (x + 1)] as f32
                + src[(y + 1) * w + (x - 1)] as f32
                + 2.0 * src[(y + 1) * w + x] as f32
                + src[(y + 1) * w + (x + 1)] as f32)
                / 16.0;
            let center = src[idx] as f32;
            let sharpened = (center + amount * (center - blur)).round().clamp(0.0, 255.0);
            dst[idx] = sharpened as u8;
        }
    }
}

fn sample_tile_linear_rgb(rgb: &RgbImage, x0: u32, y0: u32, w: u32, h: u32) -> (u8, u8, u8) {
    let mut r_sum = 0.0f32;
    let mut g_sum = 0.0f32;
    let mut b_sum = 0.0f32;

    let img_w = rgb.width() as usize;
    let max_x = (x0 + w).min(rgb.width()) as usize;
    let max_y = (y0 + h).min(rgb.height()) as usize;
    let x0_u = x0 as usize;
    let y0_u = y0 as usize;
    if x0_u >= max_x || y0_u >= max_y {
        return (0, 0, 0);
    }

    let raw = rgb.as_raw();
    for py in y0_u..max_y {
        let row = &raw[(py * img_w + x0_u) * 3..(py * img_w + max_x) * 3];
        for px in row.as_chunks::<3>().0 {
            r_sum += srgb_to_linear(px[0]);
            g_sum += srgb_to_linear(px[1]);
            b_sum += srgb_to_linear(px[2]);
        }
    }

    let denom = ((max_x - x0_u) * (max_y - y0_u)).max(1) as f32;
    (
        linear_to_srgb(r_sum / denom),
        linear_to_srgb(g_sum / denom),
        linear_to_srgb(b_sum / denom),
    )
}

fn sanitize_gamma(gamma: f32) -> f32 {
    if gamma.is_finite() && gamma > 0.0 {
        gamma
    } else {
        1.0
    }
}

fn sanitize_nonneg(v: f32) -> f32 {
    if v.is_finite() && v > 0.0 {
        v
    } else {
        0.0
    }
}

fn format_structured(
    grid: &[Vec<RenderedCell>],
    use_color: bool,
    target_width_px: f32,
    cell_height_px: f32,
) -> StructuredRender {
    let rows = grid.len() as u32;
    let total_chars: usize = grid.iter().map(Vec::len).sum();
    let mut text = String::with_capacity(total_chars + grid.len());
    let mut runs: Vec<ColorRun> = Vec::new();
    let mut utf16_pos: u32 = 0;

    // Track the open run and its last non-whitespace end so trailing whitespace is excluded,
    // while whitespace between two identical-color glyphs is folded into a single run.
    let mut open_color: Option<(u8, u8, u8)> = None;
    let mut open_start: u32 = 0;
    let mut open_ink_end: u32 = 0;

    for (row_idx, row) in grid.iter().enumerate() {
        for cell in row {
            let start = utf16_pos;
            text.push(cell.ch);
            utf16_pos += cell.ch.len_utf16() as u32;

            if !use_color || cell.ch == ' ' || cell.ch == '\u{3000}' {
                continue;
            }

            let c = (cell.r, cell.g, cell.b);
            if open_color == Some(c) {
                open_ink_end = utf16_pos;
            } else {
                if let Some((r, g, b)) = open_color {
                    runs.push(ColorRun {
                        utf16_start: open_start,
                        utf16_end: open_ink_end,
                        r,
                        g,
                        b,
                    });
                }
                open_color = Some(c);
                open_start = start;
                open_ink_end = utf16_pos;
            }
        }
        if row_idx + 1 < grid.len() {
            text.push('\n');
            utf16_pos += 1;
        }
    }

    if let Some((r, g, b)) = open_color {
        runs.push(ColorRun {
            utf16_start: open_start,
            utf16_end: open_ink_end,
            r,
            g,
            b,
        });
    }

    StructuredRender {
        text,
        runs,
        rows,
        char_count: total_chars as u32,
        target_width_px,
        cell_height_px,
    }
}

fn format_text(grid: &[Vec<RenderedCell>], use_color: bool) -> String {
    let mut output = String::new();
    for row in grid {
        let mut active_color: Option<(u8, u8, u8)> = None;
        for cell in row {
            if !use_color {
                output.push(cell.ch);
                continue;
            }
            if cell.ch == ' ' || cell.ch == '\u{3000}' {
                output.push(cell.ch);
                continue;
            }
            let c = (cell.r, cell.g, cell.b);
            if active_color != Some(c) {
                output.push_str(&format!("\x1b[38;2;{};{};{}m", c.0, c.1, c.2));
                active_color = Some(c);
            }
            output.push(cell.ch);
        }
        if active_color.is_some() {
            output.push_str("\x1b[0m");
        }
        output.push('\n');
    }
    output
}

fn format_html_body(grid: &[Vec<RenderedCell>], use_color: bool) -> String {
    let approx_cells: usize = grid.iter().map(Vec::len).sum();
    let cap = if use_color {
        approx_cells * 28
    } else {
        approx_cells + grid.len()
    };
    let mut body_content = String::with_capacity(cap);

    for row in grid {
        if !use_color {
            for cell in row {
                push_escaped_html_char(&mut body_content, cell.ch);
            }
            body_content.push('\n');
            continue;
        }

        // Merge adjacent characters sharing the exact same RGB color into a single <span>.
        let mut active_color: Option<(u8, u8, u8)> = None;
        for cell in row {
            if cell.ch == ' ' || cell.ch == '\u{3000}' {
                body_content.push(cell.ch);
                continue;
            }
            let c = (cell.r, cell.g, cell.b);
            if active_color != Some(c) {
                if active_color.is_some() {
                    body_content.push_str("</span>");
                }
                let _ = write!(
                    body_content,
                    r#"<span style="color:#{:02x}{:02x}{:02x}">"#,
                    c.0, c.1, c.2
                );
                active_color = Some(c);
            }
            push_escaped_html_char(&mut body_content, cell.ch);
        }
        if active_color.is_some() {
            body_content.push_str("</span>");
        }
        body_content.push('\n');
    }

    body_content
}

fn format_html(
    grid: &[Vec<RenderedCell>],
    opts: &RenderOptions,
    font_data: &[u8],
    font_family: &str,
    embed: bool,
    font_size_pt: f32,
    fallback_family: &str,
) -> String {
    let body_content = format_html_body(grid, opts.use_color);

    let safe_font_family = sanitize_css_font_family(font_family);
    let mut font_face = String::new();
    if embed && !font_data.is_empty() {
        let font_base64 = general_purpose::STANDARD.encode(font_data);
        let mime = detect_font_mime(font_data);
        font_face = format!(
            r#"@font-face {{
            font-family: '{}';
            src: url(data:{};base64,{});
        }}"#,
            safe_font_family, mime, font_base64
        );
    }

    let (bg_color, fg_color) = if opts.invert {
        ("#fff", "#000")
    } else {
        ("#000", "#fff")
    };

    format!(
        r##"<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>libaaa</title>
    <style>
        {}
        body {{
            background-color: {};
            color: {};
            margin: 0;
            padding: 20px;
            display: flex;
            justify-content: center;
        }}
        pre {{
            font-family: '{}', {};
            font-size: {}pt;
            line-height: normal;
            letter-spacing: 0;
            white-space: pre;
        }}
    </style>
</head>
<body>
    <pre>{}</pre>
</body>
</html>"##,
        font_face, bg_color, fg_color, safe_font_family, fallback_family, font_size_pt, body_content
    )
}

#[inline]
fn push_escaped_html_char(out: &mut String, c: char) {
    match c {
        '&' => out.push_str("&amp;"),
        '<' => out.push_str("&lt;"),
        '>' => out.push_str("&gt;"),
        '"' => out.push_str("&quot;"),
        '\'' => out.push_str("&#39;"),
        _ => out.push(c),
    }
}

pub(crate) fn sanitize_css_font_family(name: &str) -> String {
    name.chars()
        .filter(|&c| {
            !matches!(
                c,
                '\'' | '"' | '\\' | '<' | '>' | ';' | '{' | '}' | '\n' | '\r'
            )
        })
        .collect()
}

pub(crate) fn detect_font_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"OTTO") {
        "font/otf"
    } else if bytes.starts_with(b"wOF2") {
        "font/woff2"
    } else if bytes.starts_with(b"wOFF") {
        "font/woff"
    } else {
        "font/ttf"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::font::RasterizedGlyph;
    use crate::shaping::ShapingRules;
    use image::{ImageBuffer, Rgb};

    #[test]
    fn generator_handles_zero_cols_without_panicking() {
        let glyphs = vec![
            RasterizedGlyph {
                character: ' ',
                width: 8,
                height: 16,
                advance_width: 8.0,
                bitmap: vec![0; 128],
            },
            RasterizedGlyph {
                character: '@',
                width: 8,
                height: 16,
                advance_width: 8.0,
                bitmap: vec![100; 128],
            },
        ];
        let mut matcher = CharacterMatcher::new((8, 16));
        matcher.load_library(glyphs, None, None).unwrap();
        let gen = Generator::new(matcher, 8, 16, Vec::new());
        let img = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(16, 16, Rgb([200, 100, 50])));
        assert_eq!(gen.generate(&img, 0, 1, 0.0, false), "");
    }

    #[test]
    fn proportional_generator_aligns_row_widths_to_subpixel_precision() {
        let glyphs = vec![
            RasterizedGlyph {
                character: ' ',
                width: 4,
                height: 16,
                advance_width: 4.0,
                bitmap: vec![0; 64],
            },
            RasterizedGlyph {
                character: 'i',
                width: 4,
                height: 16,
                advance_width: 4.2,
                bitmap: vec![40; 64],
            },
            RasterizedGlyph {
                character: 'a',
                width: 8,
                height: 16,
                advance_width: 8.3,
                bitmap: vec![80; 128],
            },
            RasterizedGlyph {
                character: 'W',
                width: 14,
                height: 16,
                advance_width: 13.7,
                bitmap: vec![120; 224],
            },
        ];
        let mut matcher = ProportionalMatcher::new();
        matcher
            .load_library_with_rules(glyphs, ShapingRules::default())
            .unwrap();
        let gen = ProportionalGenerator::new(matcher, Vec::new());
        let img = DynamicImage::ImageRgb8(ImageBuffer::from_fn(120, 64, |_x, y| {
            let v = ((y * 255) / 63) as u8;
            Rgb([v, v, v])
        }));
        let opts = RenderOptions {
            cols: 20,
            top_k: 3,
            temp: 0.05,
            seed: Some(42),
            ..Default::default()
        };
        let (text, stats) = gen.generate_with_options(&img, &opts);
        assert!(!text.is_empty());
        assert!(stats.rows > 0);
        let max_drift = (stats.max_row_width_px - stats.target_width_px)
            .abs()
            .max((stats.min_row_width_px - stats.target_width_px).abs());
        assert!(
            max_drift <= 2.5,
            "DP row width drift too large: min={}, max={}, target={}",
            stats.min_row_width_px,
            stats.max_row_width_px,
            stats.target_width_px
        );
    }

    #[test]
    fn html_merges_adjacent_identical_color_spans() {
        let grid = vec![vec![
            RenderedCell { ch: ' ', r: 0, g: 0, b: 0 },
            RenderedCell { ch: 'A', r: 255, g: 0, b: 0 },
            RenderedCell { ch: 'B', r: 255, g: 0, b: 0 },
            RenderedCell { ch: ' ', r: 0, g: 0, b: 0 },
            RenderedCell { ch: 'C', r: 255, g: 0, b: 0 },
            RenderedCell { ch: 'D', r: 0, g: 255, b: 0 },
        ]];
        let opts = RenderOptions {
            use_color: true,
            ..Default::default()
        };
        let html = format_html(&grid, &opts, &[], "Test", false, 12.0, "monospace");
        assert!(html.contains(r#" <span style="color:#ff0000">AB C</span><span style="color:#00ff00">D</span>"#));
    }

    #[test]
    fn css_font_family_sanitizes_injection_chars() {
        assert_eq!(
            sanitize_css_font_family("MyFont'; } body { display:none } //"),
            "MyFont  body  display:none  //"
        );
    }

    #[test]
    fn alpha_flattening_composites_onto_canvas_background() {
        // Fully transparent pixels carrying bright white garbage RGB, plus semi-transparent red
        let mut rgba = image::RgbaImage::from_pixel(4, 2, image::Rgba([255, 255, 255, 0]));
        rgba.put_pixel(0, 0, image::Rgba([200, 0, 0, 128]));
        let img = DynamicImage::ImageRgba8(rgba);

        // Dark canvas (invert = false): transparent pixels become black, 50% red dims toward black
        let dark = flatten_alpha_if_needed(&img, false).to_rgb8();
        assert_eq!(dark.get_pixel(3, 1).0, [0, 0, 0]);
        assert!((dark.get_pixel(0, 0).0[0] as i32 - 100).abs() <= 1);
        assert_eq!(dark.get_pixel(0, 0).0[1], 0);

        // Light canvas (invert = true): transparent pixels become white, 50% red blends toward white
        let light = flatten_alpha_if_needed(&img, true).to_rgb8();
        assert_eq!(light.get_pixel(3, 1).0, [255, 255, 255]);
        assert!((light.get_pixel(0, 0).0[0] as i32 - 227).abs() <= 1);
        assert!((light.get_pixel(0, 0).0[1] as i32 - 127).abs() <= 1);
    }

    #[test]
    fn proportional_temporal_does_not_tear_on_localized_motion() {
        let glyphs = vec![
            RasterizedGlyph {
                character: ' ',
                width: 6,
                height: 16,
                advance_width: 6.0,
                bitmap: vec![0; 96],
            },
            RasterizedGlyph {
                character: '@',
                width: 10,
                height: 16,
                advance_width: 10.0,
                bitmap: vec![120; 160],
            },
        ];
        let mut matcher = ProportionalMatcher::new();
        matcher
            .load_library_with_rules(glyphs, ShapingRules::default())
            .unwrap();

        // Wide frame (320x32 -> 2 rows of 16px). Frame 1 is black; Frame 2 adds a small 16px bright
        // spot in row 0 only (5% of row width -> row-wide MAD would be ~0.05 or less, while local
        // block MAD is 1.0). Row 0 MUST re-render; row 1 MUST be reused.
        let frame0 = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(320, 32, Rgb([0, 0, 0])));
        let mut frame1_buf = ImageBuffer::from_pixel(320, 32, Rgb([0, 0, 0]));
        for y in 0..16 {
            for x in 150..160 {
                frame1_buf.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        let frame1 = DynamicImage::ImageRgb8(frame1_buf);
        let opts = RenderOptions {
            cols: 40,
            temp: 0.0,
            dither: 0.0,
            sharpen: 0.0,
            seed: Some(1),
            ..Default::default()
        };

        let mut tracker = TemporalTracker::new();
        let (body0, _) =
            render_proportional_frame_body(&matcher, &frame0, &opts, false, Some(&mut tracker), 0.03, None);
        let (body1, _) =
            render_proportional_frame_body(&matcher, &frame1, &opts, false, Some(&mut tracker), 0.03, None);

        assert!(!body0.contains('@'));
        assert!(
            body1.lines().next().unwrap_or("").contains('@'),
            "localized moving object in row 0 must trigger re-render"
        );
        // 2 rows in frame0 (0 reused) + 2 rows in frame1 (only row 1 reused) -> 1 reused of 4
        assert_eq!(tracker.stats.total_units, 4);
        assert_eq!(tracker.stats.reused_units, 1);
    }

    #[test]
    fn temporal_tracker_prevents_slow_drift_ghosting() {
        let glyphs = vec![
            RasterizedGlyph {
                character: ' ',
                width: 8,
                height: 16,
                advance_width: 8.0,
                bitmap: vec![0; 128],
            },
            RasterizedGlyph {
                character: '@',
                width: 8,
                height: 16,
                advance_width: 8.0,
                bitmap: vec![120; 128],
            },
        ];
        let mut matcher = CharacterMatcher::new((8, 16));
        matcher.load_library(glyphs, None, None).unwrap();
        let opts = RenderOptions {
            cols: 4,
            temp: 0.0,
            dither: 0.0,
            sharpen: 0.0,
            seed: Some(1),
            ..Default::default()
        };

        // Increase brightness by +4/255 (~0.0157 < 0.03 threshold) each frame across 50 frames.
        // Without selective reference luma updates, the canvas would stay frozen on ' ' forever.
        let mut tracker = TemporalTracker::new();
        let mut last = String::new();
        for step in 0..=50u8 {
            let v = step.saturating_mul(4);
            let img = DynamicImage::ImageRgb8(ImageBuffer::from_pixel(32, 32, Rgb([v, v, v])));
            last = render_mono_frame_body(
                &matcher,
                8,
                16,
                &img,
                &opts,
                false,
                Some(&mut tracker),
                0.03,
                None,
            );
        }
        assert!(
            last.contains('@'),
            "slow brightness drift must eventually re-render instead of staying frozen"
        );
    }

    #[test]
    fn structured_format_tracks_utf16_offsets_and_merges_runs_across_whitespace() {
        let grid = vec![
            vec![
                RenderedCell { ch: ' ', r: 0, g: 0, b: 0 },
                RenderedCell { ch: 'A', r: 255, g: 0, b: 0 },
                RenderedCell { ch: ' ', r: 10, g: 20, b: 30 },
                RenderedCell { ch: 'B', r: 255, g: 0, b: 0 },
            ],
            vec![
                RenderedCell { ch: 'C', r: 255, g: 0, b: 0 },
                RenderedCell { ch: '\u{1F600}', r: 0, g: 255, b: 0 }, // 2 UTF-16 code units
                RenderedCell { ch: 'D', r: 0, g: 0, b: 255 },
                RenderedCell { ch: ' ', r: 0, g: 0, b: 0 },
            ],
        ];
        let s = format_structured(&grid, true, 64.0, 16.0);
        assert_eq!(s.text, " A B\nC\u{1F600}D ");
        assert_eq!(s.rows, 2);
        assert_eq!(s.char_count, 8);
        assert_eq!(
            s.runs,
            vec![
                // "A B\nC" -> UTF-16 indices [1, 6)
                ColorRun { utf16_start: 1, utf16_end: 6, r: 255, g: 0, b: 0 },
                // surrogate pair at [6, 8)
                ColorRun { utf16_start: 6, utf16_end: 8, r: 0, g: 255, b: 0 },
                // 'D' at [8, 9), trailing space excluded
                ColorRun { utf16_start: 8, utf16_end: 9, r: 0, g: 0, b: 255 },
            ]
        );

        let mono = format_structured(&grid, false, 64.0, 16.0);
        assert!(mono.runs.is_empty());
        assert_eq!(mono.text, s.text);
    }
}
