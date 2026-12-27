use clap::{Args, Parser, Subcommand, ValueEnum};
use image::{DynamicImage, GenericImageView, GrayImage, RgbImage, RgbaImage};
use libaaa_core::animation::{TemporalTracker, DEFAULT_TEMPORAL_THRESHOLD};
use libaaa_core::color::ColorMode;
use libaaa_core::decode::{decode_image_bytes, decode_image_path};
use libaaa_core::engine::{Engine, EngineRenderConfig, LibraryMetrics};
use libaaa_core::font::{
    inspect_font, parse_variations, FontLoadOptions, FontManager, LineHeightMode,
};
use libaaa_core::generator::{LayoutMode, RenderOptions};
use libaaa_core::shaping::DEFAULT_KERN_THRESHOLD_PX;
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliColorMode {
    /// Compensate foreground perceptual lightness in Oklab by glyph ink density
    Compensated,
    /// Constant V = 1.0, delegating luminance entirely to glyph density
    Constant,
    /// Use original linear-averaged tile RGB directly
    Original,
}

impl From<CliColorMode> for ColorMode {
    fn from(m: CliColorMode) -> Self {
        match m {
            CliColorMode::Compensated => ColorMode::Compensated,
            CliColorMode::Constant => ColorMode::ConstantValue,
            CliColorMode::Original => ColorMode::Original,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliLayoutMode {
    /// Fixed-column monospace grid
    Mono,
    /// Variable-width proportional typesetting with 1D DP and OpenType kerning/ligature avoidance
    Proportional,
}

impl From<CliLayoutMode> for LayoutMode {
    fn from(m: CliLayoutMode) -> Self {
        match m {
            CliLayoutMode::Mono => LayoutMode::Mono,
            CliLayoutMode::Proportional => LayoutMode::Proportional,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliLineHeightMode {
    /// Always use hhea line metrics (ascent - descent + line_gap)
    Hhea,
    /// Follow OS/2 fsSelection USE_TYPO_METRICS, falling back to hhea
    #[value(alias = "auto")]
    Typo,
    /// Follow Windows DirectWrite metrics (OS/2 sTypo when USE_TYPO_METRICS is set, else usWin)
    Win,
}

impl From<CliLineHeightMode> for LineHeightMode {
    fn from(m: CliLineHeightMode) -> Self {
        match m {
            CliLineHeightMode::Hhea => LineHeightMode::Hhea,
            CliLineHeightMode::Typo => LineHeightMode::Typo,
            CliLineHeightMode::Win => LineHeightMode::Win,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum RawPixelFormat {
    /// 3 bytes per pixel (R, G, B)
    Rgb24,
    /// 4 bytes per pixel (R, G, B, A)
    Rgba,
    /// 1 byte per pixel (luminance)
    Gray8,
}

impl RawPixelFormat {
    fn bytes_per_pixel(self) -> usize {
        match self {
            RawPixelFormat::Rgb24 => 3,
            RawPixelFormat::Rgba => 4,
            RawPixelFormat::Gray8 => 1,
        }
    }

    fn decode_frame(self, width: u32, height: u32, buf: Vec<u8>) -> Result<DynamicImage, String> {
        match self {
            RawPixelFormat::Rgb24 => RgbImage::from_raw(width, height, buf)
                .map(DynamicImage::ImageRgb8)
                .ok_or_else(|| "rgb24 frame buffer size mismatch".to_string()),
            RawPixelFormat::Rgba => RgbaImage::from_raw(width, height, buf)
                .map(DynamicImage::ImageRgba8)
                .ok_or_else(|| "rgba frame buffer size mismatch".to_string()),
            RawPixelFormat::Gray8 => GrayImage::from_raw(width, height, buf)
                .map(DynamicImage::ImageLuma8)
                .ok_or_else(|| "gray8 frame buffer size mismatch".to_string()),
        }
    }
}

#[derive(Args, Debug, Clone)]
struct RenderArgs {
    /// Local path to the font file
    #[arg(short, long)]
    font: PathBuf,

    /// Face index inside a TTC/OTC font collection (0 for standalone fonts)
    #[arg(long, default_value_t = 0)]
    face_index: u32,

    /// Variable font axis coordinates (e.g. --var wght=700 --var wdth=100 or --var wght=700,wdth=100)
    #[arg(long = "var", value_name = "TAG=VALUE")]
    variations: Vec<String>,

    /// Font size (pt)
    #[arg(short, long, default_value_t = 12.0)]
    size: f32,

    /// Resolution (DPI)
    #[arg(short, long, default_value_t = 96.0)]
    dpi: f32,

    /// Output column count (proportional mode: target width in average glyph widths)
    #[arg(short, long, default_value_t = 80)]
    cols: u32,

    /// Layout engine mode
    #[arg(long, value_enum, default_value_t = CliLayoutMode::Mono)]
    layout: CliLayoutMode,

    /// Vertical line-height metric source (hhea, typo/auto, win)
    #[arg(long, value_enum, default_value_t = CliLineHeightMode::Hhea)]
    line_height_mode: CliLineHeightMode,

    /// Optional explicit line height in pixels overriding automatic font metrics
    #[arg(long)]
    line_height_px: Option<f32>,

    /// Kerning pixel threshold for fallback avoidance in proportional mode
    #[arg(long, default_value_t = DEFAULT_KERN_THRESHOLD_PX)]
    kern_threshold: f32,

    /// Candidate pool size (Top-K)
    #[arg(long, default_value_t = 5)]
    top_k: usize,

    /// Character whitelist
    #[arg(long)]
    whitelist: Option<String>,

    /// Character blacklist
    #[arg(long)]
    blacklist: Option<String>,

    /// Allow Unicode block elements
    #[arg(long, default_value_t = false)]
    allow_blocks: bool,

    /// Character set preset (simple, ascii, extended, cjk)
    #[arg(long, conflicts_with = "whitelist")]
    preset: Option<String>,

    /// Enable color output (ANSI TrueColor or HTML)
    #[arg(long, default_value_t = false)]
    color: bool,

    /// Color tinting strategy when --color is enabled
    #[arg(long, value_enum, default_value_t = CliColorMode::Compensated)]
    color_mode: CliColorMode,

    /// Invert brightness for light backgrounds
    #[arg(long, default_value_t = false)]
    invert: bool,

    /// Gamma correction applied to matching luma
    #[arg(long, default_value_t = 1.0)]
    gamma: f32,

    /// Unsharp mask strength applied to matching luma (0.0 disables)
    #[arg(long, default_value_t = 0.35)]
    sharpen: f32,

    /// Error diffusion dithering strength (0.0 disables)
    #[arg(long, default_value_t = 0.25)]
    dither: f32,

    /// Adjacent repetition penalty (0.0 disables)
    #[arg(long, default_value_t = 0.06)]
    repeat_penalty: f32,

    /// Optional RNG seed for reproducible Top-K sampling
    #[arg(long)]
    seed: Option<u64>,

    /// Suppress diagnostic output on stderr
    #[arg(short, long, default_value_t = false)]
    quiet: bool,
}

impl RenderArgs {
    fn font_load_options(&self) -> Result<FontLoadOptions, io::Error> {
        let mut parsed = Vec::new();
        for spec in &self.variations {
            let mut items = parse_variations(spec)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
            parsed.append(&mut items);
        }
        Ok(FontLoadOptions {
            face_index: self.face_index,
            variations: parsed,
        })
    }

    fn to_engine_config(
        &self,
        temp: f32,
        html: bool,
        embed_font: bool,
        font_name: String,
    ) -> EngineRenderConfig {
        EngineRenderConfig {
            size_pt: self.size,
            dpi: self.dpi,
            layout: self.layout.into(),
            line_height_mode: self.line_height_mode.into(),
            line_height_px: self.line_height_px,
            kern_threshold: self.kern_threshold,
            preset: self.preset.clone(),
            whitelist: self.whitelist.clone(),
            blacklist: self.blacklist.clone(),
            allow_blocks: self.allow_blocks,
            html,
            embed_font,
            font_name,
            render: RenderOptions {
                cols: self.cols,
                top_k: self.top_k,
                temp,
                use_color: self.color,
                color_mode: self.color_mode.into(),
                invert: self.invert,
                gamma: self.gamma,
                sharpen: self.sharpen,
                dither: self.dither,
                repeat_penalty: self.repeat_penalty,
                kern_threshold: self.kern_threshold,
                seed: self.seed,
            },
        }
    }
}

#[derive(Parser)]
#[command(author, version, about = "Font-aware ASCII and proportional typesetting art engine")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
#[allow(clippy::large_enum_variant)]
enum Commands {
    /// Inspect font metrics and preview rasterized glyphs
    TestFont {
        /// Local path to the font file
        #[arg(short, long)]
        path: PathBuf,

        /// Face index inside a TTC/OTC font collection (0 for standalone fonts)
        #[arg(long, default_value_t = 0)]
        face_index: u32,

        /// Variable font axis coordinates (e.g. --var wght=700)
        #[arg(long = "var", value_name = "TAG=VALUE")]
        variations: Vec<String>,

        /// Font size (pt)
        #[arg(short, long, default_value_t = 12.0)]
        size: f32,

        /// Resolution (DPI)
        #[arg(short, long, default_value_t = 96.0)]
        dpi: f32,
    },
    /// Generate static ASCII or proportional typesetting art
    Generate {
        /// Input image path (reads from stdin if omitted)
        #[arg(short, long)]
        input: Option<PathBuf>,

        /// Output file path (writes UTF-8 directly; writes to stdout if omitted)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Sampling temperature (0.0 for deterministic top-1)
        #[arg(long, default_value_t = 0.1)]
        temp: f32,

        /// Output self-contained HTML
        #[arg(long, default_value_t = false)]
        html: bool,

        /// Embed font data in HTML as Base64
        #[arg(long, default_value = "true", action = clap::ArgAction::Set)]
        embed_font: bool,

        /// CSS font-family name used in HTML
        #[arg(long, default_value = "CustomFont")]
        font_name: String,

        #[command(flatten)]
        render: RenderArgs,
    },
    /// Render an animated GIF, APNG, or WebP to terminal ANSI playback or self-contained HTML
    Animate {
        /// Input animation path (GIF / APNG / WebP; reads from stdin if omitted)
        #[arg(short, long)]
        input: Option<PathBuf>,

        /// Output HTML file path (used with --html; writes to stdout if omitted)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// Sampling temperature (defaults to 0.0 to avoid frame-to-frame flicker)
        #[arg(long, default_value_t = 0.0)]
        temp: f32,

        /// Export self-contained animated HTML instead of terminal playback
        #[arg(long, default_value_t = false)]
        html: bool,

        /// Embed font data in HTML as Base64
        #[arg(long, default_value = "true", action = clap::ArgAction::Set)]
        embed_font: bool,

        /// CSS font-family name used in HTML
        #[arg(long, default_value = "CustomFont")]
        font_name: String,

        /// Loop count (0 for infinite; defaults to 1 in terminal and infinite in HTML)
        #[arg(long)]
        loops: Option<u32>,

        /// Override GIF frame timing with fixed frames per second
        #[arg(long)]
        fps: Option<f32>,

        /// Temporal anti-flicker luma MAD threshold (0.0 disables)
        #[arg(long, default_value_t = DEFAULT_TEMPORAL_THRESHOLD)]
        temporal_threshold: f32,

        /// Omit ANSI cursor positioning codes during terminal playback
        #[arg(long, default_value_t = false)]
        no_cursor: bool,

        #[command(flatten)]
        render: RenderArgs,
    },
    /// Stream raw video frames from stdin (e.g. piped from ffmpeg rawvideo)
    Stream {
        /// Raw frame width in pixels
        #[arg(short = 'W', long)]
        width: u32,

        /// Raw frame height in pixels
        #[arg(short = 'H', long)]
        height: u32,

        /// Raw pixel format on stdin
        #[arg(long, value_enum, default_value_t = RawPixelFormat::Rgb24)]
        format: RawPixelFormat,

        /// Optional frame pacing limit (frames per second)
        #[arg(long)]
        fps: Option<f32>,

        /// Optional maximum number of frames to process
        #[arg(long)]
        max_frames: Option<usize>,

        /// Sampling temperature (defaults to 0.0 to avoid frame-to-frame flicker)
        #[arg(long, default_value_t = 0.0)]
        temp: f32,

        /// Temporal anti-flicker luma MAD threshold (0.0 disables)
        #[arg(long, default_value_t = DEFAULT_TEMPORAL_THRESHOLD)]
        temporal_threshold: f32,

        /// Omit ANSI cursor positioning codes (for piping raw text frames)
        #[arg(long, default_value_t = false)]
        no_cursor: bool,

        #[command(flatten)]
        render: RenderArgs,
    },
    /// Debug image tiling (font independent)
    DebugTiling {
        /// Input image path
        #[arg(short, long)]
        input: PathBuf,

        /// Tile width (pixels)
        #[arg(short = 'w', long, default_value_t = 8)]
        tile_w: u32,

        /// Tile height (pixels)
        #[arg(short = 'H', long, default_value_t = 16)]
        tile_h: u32,

        /// Scaled column count
        #[arg(short, long, default_value_t = 40)]
        cols: u32,
    },
}

struct CursorGuard {
    active: bool,
}

impl CursorGuard {
    fn enter(enable: bool) -> io::Result<Self> {
        if enable {
            let mut out = io::stdout().lock();
            out.write_all(b"\x1b[?25l\x1b[2J\x1b[H")?;
            out.flush()?;
        }
        Ok(Self { active: enable })
    }
}

impl Drop for CursorGuard {
    fn drop(&mut self) {
        if self.active {
            let mut out = io::stdout().lock();
            let _ = out.write_all(b"\x1b[?25h");
            let _ = out.flush();
        }
    }
}

fn print_library_metrics(metrics: &LibraryMetrics) {
    match metrics {
        LibraryMetrics::Mono(info) => {
            if let Some(ref w) = info.warning {
                eprintln!("warn: {}", w);
            }
            eprintln!(
                "library: layout=mono glyphs={} cell={}x{}px adv={:.2}px lh={:.2}px density={:.3}..{:.3}",
                info.loaded_count,
                info.cell_width,
                info.cell_height,
                info.advance_width,
                info.exact_cell_height,
                info.min_density,
                info.max_density
            );
        }
        LibraryMetrics::Proportional(info) => {
            eprintln!(
                "library: layout=proportional buckets={} glyphs={} height={}px lh={:.2}px adv={:.2}..{:.2}px avg={:.2}px kern={} ligatures={}",
                info.bucket_count,
                info.loaded_count,
                info.cell_height,
                info.exact_cell_height,
                info.min_advance_width,
                info.max_advance_width,
                info.avg_advance_width,
                info.kerning_pairs,
                info.ligature_rules
            );
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    match cli.command {
        Commands::TestFont {
            path,
            face_index,
            variations,
            size,
            dpi,
        } => {
            let font_data = read_file(&path)?;
            if let Ok(info) = inspect_font(&font_data) {
                if info.is_collection {
                    eprintln!("collection: {} faces", info.faces.len());
                    for f in &info.faces {
                        eprintln!(
                            "  [{}] {} ({}){}{}",
                            f.index,
                            f.family,
                            f.style,
                            if f.is_monospace { " [mono]" } else { "" },
                            if f.is_variable { " [var]" } else { "" }
                        );
                    }
                }
                if let Some(face_info) = info.faces.get(face_index as usize) {
                    if !face_info.axes.is_empty() {
                        let axes_summary: Vec<String> = face_info
                            .axes
                            .iter()
                            .map(|a| format!("{}={}..{} (default {})", a.tag, a.min, a.max, a.default))
                            .collect();
                        eprintln!("axes: {}", axes_summary.join(", "));
                    }
                }
            }

            let mut parsed_vars = Vec::new();
            for spec in &variations {
                parsed_vars.append(
                    &mut parse_variations(spec)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?,
                );
            }
            let opts = FontLoadOptions {
                face_index,
                variations: parsed_vars,
            };
            let manager = FontManager::with_options(&font_data, &opts)
                .map_err(|e| format!("failed to load font: {}", e))?;

            let is_mono = manager.is_monospace();
            let glyphs = manager
                .rasterize_all_chars(size, dpi)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;

            eprintln!(
                "font: {} | size={}pt @{}dpi | glyphs={}",
                if is_mono { "monospace" } else { "proportional" },
                size,
                dpi,
                glyphs.len()
            );

            for (i, glyph) in glyphs.iter().take(10).enumerate() {
                eprintln!(
                    "  U+{:04X} '{}'  {}x{}px  adv={:.2}px",
                    glyph.character as u32,
                    glyph.character,
                    glyph.width,
                    glyph.height,
                    glyph.advance_width
                );
                if i < 3 {
                    eprintln!("{}", glyph.to_visual_string());
                }
            }
        }
        Commands::Generate {
            input,
            output,
            temp,
            html,
            embed_font,
            font_name,
            render,
        } => {
            let font_data = read_file(&render.font)?;
            let load_opts = render.font_load_options()?;
            let engine = Engine::with_options(font_data, load_opts)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            let img = if let Some(p) = input {
                decode_image_path(&p)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            } else {
                let mut buffer = Vec::new();
                io::stdin().read_to_end(&mut buffer)?;
                decode_image_bytes(&buffer)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            };

            let cfg = render.to_engine_config(temp, html, embed_font, font_name);
            let out = engine
                .render(&img, &cfg)
                .map_err(io::Error::other)?;

            if !render.quiet {
                print_library_metrics(&out.library);
                if let Some(ref stats) = out.proportional_stats {
                    eprintln!(
                        "render: rows={} chars={} width={:.1}..{:.1}px target={:.1}px fallbacks={}",
                        stats.rows,
                        stats.total_chars,
                        stats.min_row_width_px,
                        stats.max_row_width_px,
                        stats.target_width_px,
                        stats.kern_fallbacks
                    );
                }
            }

            if let Some(out_path) = output {
                std::fs::write(&out_path, out.content.as_bytes())?;
            } else {
                print!("{}", out.content);
            }
        }
        Commands::Animate {
            input,
            output,
            temp,
            html,
            embed_font,
            font_name,
            loops,
            fps,
            temporal_threshold,
            no_cursor,
            render,
        } => {
            let font_data = read_file(&render.font)?;
            let load_opts = render.font_load_options()?;
            let engine = Engine::with_options(font_data, load_opts)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            let anim_bytes = if let Some(p) = input {
                read_file(&p)?
            } else {
                let mut buffer = Vec::new();
                io::stdin().read_to_end(&mut buffer)?;
                buffer
            };

            let cfg = render.to_engine_config(temp, html, embed_font, font_name);
            let loop_html = loops != Some(1);
            let terminal_loops = loops.unwrap_or(1);
            let anim = engine
                .render_animation_bytes(&anim_bytes, &cfg, temporal_threshold, loop_html, fps)
                .map_err(io::Error::other)?;

            if !render.quiet {
                print_library_metrics(&anim.library);
                eprintln!(
                    "animate: frames={} temporal_reuse={:.1}%",
                    anim.frames.len(),
                    anim.temporal.reuse_ratio() * 100.0
                );
            }

            if html {
                let doc = anim.html_document.unwrap_or_default();
                if let Some(out_path) = output {
                    std::fs::write(&out_path, doc.as_bytes())?;
                } else {
                    print!("{}", doc);
                }
            } else {
                let _cursor = CursorGuard::enter(!no_cursor)?;
                let mut pass = 0u32;
                loop {
                    for frame in &anim.frames {
                        {
                            let mut stdout = io::stdout().lock();
                            if !no_cursor {
                                stdout.write_all(b"\x1b[H")?;
                            }
                            stdout.write_all(frame.body.as_bytes())?;
                            stdout.flush()?;
                        }
                        std::thread::sleep(Duration::from_millis(frame.delay_ms as u64));
                    }
                    pass += 1;
                    if terminal_loops > 0 && pass >= terminal_loops {
                        break;
                    }
                }
            }
        }
        Commands::Stream {
            width,
            height,
            format,
            fps,
            max_frames,
            temp,
            temporal_threshold,
            no_cursor,
            render,
        } => {
            if width == 0 || height == 0 {
                return Err("width and height must be > 0".into());
            }
            let frame_bytes = (width as usize)
                .checked_mul(height as usize)
                .and_then(|n| n.checked_mul(format.bytes_per_pixel()))
                .ok_or("frame dimensions overflow")?;

            let font_data = read_file(&render.font)?;
            let load_opts = render.font_load_options()?;
            let engine = Engine::with_options(font_data, load_opts)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let cfg = render.to_engine_config(temp, false, false, "CustomFont".to_string());

            let target_frame_dur = fps
                .filter(|f| f.is_finite() && *f > 0.0)
                .map(|f| Duration::from_secs_f64(1.0 / f as f64));

            let mut tracker = TemporalTracker::new();
            let mut stdin = io::stdin().lock();
            let mut raw_buf = vec![0u8; frame_bytes];
            let mut frames_rendered = 0usize;
            let mut logged_library = false;
            let start_all = Instant::now();

            let _cursor = CursorGuard::enter(!no_cursor)?;

            loop {
                if let Some(limit) = max_frames {
                    if frames_rendered >= limit {
                        break;
                    }
                }

                let frame_start = Instant::now();
                if !read_exact_or_eof(&mut stdin, &mut raw_buf)? {
                    break;
                }

                let img = format
                    .decode_frame(width, height, raw_buf.clone())
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

                let out = engine
                    .render_frame(&img, &cfg, Some(&mut tracker), temporal_threshold)
                    .map_err(io::Error::other)?;

                if !logged_library && !render.quiet {
                    print_library_metrics(&out.library);
                    logged_library = true;
                }

                {
                    let mut stdout = io::stdout().lock();
                    if !no_cursor {
                        stdout.write_all(b"\x1b[H")?;
                    }
                    stdout.write_all(out.content.as_bytes())?;
                    stdout.flush()?;
                }

                frames_rendered += 1;

                if let Some(target) = target_frame_dur {
                    let elapsed = frame_start.elapsed();
                    if elapsed < target {
                        std::thread::sleep(target - elapsed);
                    }
                }
            }

            if !render.quiet {
                let total_s = start_all.elapsed().as_secs_f64().max(1e-6);
                eprintln!(
                    "stream: frames={} elapsed={:.2}s fps={:.1} temporal_reuse={:.1}%",
                    frames_rendered,
                    total_s,
                    frames_rendered as f64 / total_s,
                    tracker.stats.reuse_ratio() * 100.0
                );
            }
        }
        Commands::DebugTiling {
            input,
            tile_w,
            tile_h,
            cols,
        } => {
            if tile_w == 0 || tile_h == 0 || cols == 0 {
                return Err("tile_w, tile_h, and cols must be > 0".into());
            }
            let img = decode_image_path(&input)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            let (img_width, img_height) = img.dimensions();

            let cell_aspect = tile_w as f32 / tile_h as f32;
            let img_aspect = img_height as f32 / img_width as f32;
            let rows = (cols as f32 * img_aspect * cell_aspect).round().max(1.0) as u32;

            eprintln!(
                "tiling: image={}x{} tile={}x{} grid={}x{}",
                img_width, img_height, tile_w, tile_h, cols, rows
            );

            let resized_img = img.resize_exact(
                cols * tile_w,
                rows * tile_h,
                image::imageops::FilterType::Lanczos3,
            );
            let luma_img = resized_img.to_luma8();

            for y in 0..rows {
                for x in 0..cols {
                    let mut sum = 0u64;
                    for ty in 0..tile_h {
                        for tx in 0..tile_w {
                            sum += luma_img.get_pixel(x * tile_w + tx, y * tile_h + ty)[0] as u64;
                        }
                    }
                    let avg = (sum / (tile_w * tile_h) as u64) as u8;
                    let c = match avg {
                        0..=31 => ' ',
                        32..=95 => '░',
                        96..=159 => '▒',
                        160..=223 => '▓',
                        _ => '█',
                    };
                    print!("{}{}", c, c);
                }
                println!();
            }
        }
    }

    Ok(())
}

/// Reads an exact full frame from `reader`. Returns `Ok(false)` on EOF (including trailing partial frames).
fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> io::Result<bool> {
    let mut read_total = 0usize;
    while read_total < buf.len() {
        match reader.read(&mut buf[read_total..])? {
            0 => return Ok(false),
            n => read_total += n,
        }
    }
    Ok(true)
}

fn read_file(path: &PathBuf) -> Result<Vec<u8>, io::Error> {
    let mut file = File::open(path)?;
    let mut data = Vec::new();
    file.read_to_end(&mut data)?;
    Ok(data)
}
