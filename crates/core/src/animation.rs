use crate::generator::{detect_font_mime, sanitize_css_font_family, LayoutMode};
use base64::{engine::general_purpose, Engine as _};
use image::codecs::gif::GifDecoder;
use image::codecs::png::PngDecoder;
use image::codecs::webp::WebPDecoder;
use image::{AnimationDecoder, DynamicImage, Frame, ImageFormat};
use std::io::Cursor;

/// Default mean absolute pixel luma difference (in `[0.0, 1.0]`) below which a cell (mono)
/// or row (proportional) reuses the previous frame's matched character(s) to prevent flicker.
pub const DEFAULT_TEMPORAL_THRESHOLD: f32 = 0.03;

/// A single rendered animation frame paired with its display duration.
#[derive(Debug, Clone)]
pub struct AnimationFrame {
    /// Rendered frame content (plain/ANSI text, or inner `<pre>` HTML markup when `html == true`).
    pub body: String,
    /// Frame display duration in milliseconds.
    pub delay_ms: u32,
}

/// Cumulative temporal stability statistics across an animation or frame stream.
#[derive(Debug, Clone, Default)]
pub struct TemporalStats {
    pub reused_units: u64,
    pub total_units: u64,
}

impl TemporalStats {
    pub fn reuse_ratio(&self) -> f32 {
        if self.total_units == 0 {
            0.0
        } else {
            self.reused_units as f32 / self.total_units as f32
        }
    }
}

/// Cached previous-frame state for temporal anti-flicker stabilization across animation frames
/// or raw video streams.
#[derive(Debug, Default)]
pub struct TemporalTracker {
    pub(crate) luma_w: u32,
    pub(crate) luma_h: u32,
    pub(crate) prev_luma: Vec<u8>,
    pub(crate) mono_cols: usize,
    pub(crate) mono_rows: usize,
    pub(crate) prev_mono_cells: Vec<(char, f32)>,
    pub(crate) prop_rows: usize,
    pub(crate) prev_prop_rows: Vec<Vec<(char, f32, f32, f32)>>, // (ch, norm_density, start_x, advance)
    pub stats: TemporalStats,
}

impl TemporalTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets cached frame state (e.g., on scene cut or geometry change).
    pub fn reset(&mut self) {
        self.luma_w = 0;
        self.luma_h = 0;
        self.prev_luma.clear();
        self.mono_cols = 0;
        self.mono_rows = 0;
        self.prev_mono_cells.clear();
        self.prop_rows = 0;
        self.prev_prop_rows.clear();
    }
}

/// Decodes all composited RGBA frames and their millisecond delays from an animated GIF, APNG,
/// or animated WebP byte slice (detected automatically via magic bytes).
/// Static PNG and static WebP inputs gracefully decode as single-frame animations.
pub fn decode_animation_frames(bytes: &[u8]) -> Result<Vec<(DynamicImage, u32)>, String> {
    let format =
        image::guess_format(bytes).map_err(|e| format!("failed to detect animation format: {}", e))?;

    match format {
        ImageFormat::Gif => decode_gif_frames(bytes),
        ImageFormat::Png => {
            let decoder = PngDecoder::new(Cursor::new(bytes))
                .map_err(|e| format!("failed to decode png header: {}", e))?;
            if decoder.is_apng() {
                let frames = decoder
                    .apng()
                    .into_frames()
                    .collect_frames()
                    .map_err(|e| format!("failed to decode apng frames: {}", e))?;
                collect_frame_tuples(frames, "apng")
            } else {
                let img = DynamicImage::from_decoder(decoder)
                    .map_err(|e| format!("failed to decode static png: {}", e))?;
                Ok(vec![(img, 100)])
            }
        }
        ImageFormat::WebP => {
            let decoder = WebPDecoder::new(Cursor::new(bytes))
                .map_err(|e| format!("failed to decode webp header: {}", e))?;
            if decoder.has_animation() {
                let frames = decoder
                    .into_frames()
                    .collect_frames()
                    .map_err(|e| format!("failed to decode webp frames: {}", e))?;
                collect_frame_tuples(frames, "webp")
            } else {
                let img = DynamicImage::from_decoder(decoder)
                    .map_err(|e| format!("failed to decode static webp: {}", e))?;
                Ok(vec![(img, 100)])
            }
        }
        other => Err(format!(
            "format {:?} is not supported for animation (supported: GIF, APNG, WebP)",
            other
        )),
    }
}

/// Decodes all composited RGBA frames of an animation for frame-synchronized preview overlays,
/// optionally downscaling frames whose longer edge exceeds `max_dim` (0 disables downscaling).
pub fn decode_animation_rgba_frames(
    bytes: &[u8],
    max_dim: u32,
) -> Result<(u32, u32, Vec<Vec<u8>>), String> {
    let decoded = decode_animation_frames(bytes)?;
    let (orig_w, orig_h) = (decoded[0].0.width(), decoded[0].0.height());
    let (target_w, target_h) = if max_dim > 0 && (orig_w > max_dim || orig_h > max_dim) {
        let scale = max_dim as f32 / orig_w.max(orig_h) as f32;
        (
            ((orig_w as f32 * scale).round() as u32).max(1),
            ((orig_h as f32 * scale).round() as u32).max(1),
        )
    } else {
        (orig_w, orig_h)
    };

    let mut out = Vec::with_capacity(decoded.len());
    for (img, _) in decoded {
        let rgba = if img.width() != target_w || img.height() != target_h {
            img.resize_exact(target_w, target_h, image::imageops::FilterType::Triangle)
                .to_rgba8()
        } else {
            img.to_rgba8()
        };
        out.push(rgba.into_raw());
    }
    Ok((target_w, target_h, out))
}

/// Decodes all composited RGBA frames and their millisecond delays from an animated GIF byte slice.
pub fn decode_gif_frames(gif_bytes: &[u8]) -> Result<Vec<(DynamicImage, u32)>, String> {
    let decoder = GifDecoder::new(Cursor::new(gif_bytes))
        .map_err(|e| format!("failed to decode gif header: {}", e))?;
    let frames = decoder
        .into_frames()
        .collect_frames()
        .map_err(|e| format!("failed to decode gif frames: {}", e))?;
    collect_frame_tuples(frames, "gif")
}

fn collect_frame_tuples(
    frames: Vec<Frame>,
    label: &str,
) -> Result<Vec<(DynamicImage, u32)>, String> {
    if frames.is_empty() {
        return Err(format!("{} contains no frames", label));
    }

    let mut out = Vec::with_capacity(frames.len());
    for frame in frames {
        let (numer, denom) = frame.delay().numer_denom_ms();
        let raw_ms = numer.checked_div(denom).unwrap_or(0);
        let delay_ms = if raw_ms == 0 {
            100
        } else {
            raw_ms.clamp(20, 10_000)
        };
        out.push((DynamicImage::ImageRgba8(frame.into_buffer()), delay_ms));
    }
    Ok(out)
}

/// Wraps rendered inner-`<pre>` HTML frames into a single self-contained animated HTML document.
#[allow(clippy::too_many_arguments)]
pub fn format_animated_html(
    frames: &[AnimationFrame],
    font_data: &[u8],
    font_family: &str,
    embed: bool,
    font_size_pt: f32,
    invert: bool,
    layout: LayoutMode,
    loop_anim: bool,
) -> String {
    let safe_font_family = sanitize_css_font_family(font_family);
    let fallback_family = match layout {
        LayoutMode::Mono => "monospace",
        LayoutMode::Proportional => "sans-serif",
    };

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

    let (bg_color, fg_color) = if invert {
        ("#fff", "#000")
    } else {
        ("#000", "#fff")
    };

    // Encode frames as safe JSON string array (escaping `</` to prevent premature `</script>` termination)
    let mut frames_json = String::from("[");
    let mut delays_json = String::from("[");
    for (i, frame) in frames.iter().enumerate() {
        if i > 0 {
            frames_json.push(',');
            delays_json.push(',');
        }
        push_json_string(&mut frames_json, &frame.body);
        delays_json.push_str(&frame.delay_ms.to_string());
    }
    frames_json.push(']');
    delays_json.push(']');

    let initial_frame = frames.first().map(|f| f.body.as_str()).unwrap_or("");
    let loop_js = if loop_anim { "true" } else { "false" };

    format!(
        r##"<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>libaaa animation</title>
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
            cursor: pointer;
            user-select: text;
        }}
    </style>
</head>
<body>
    <pre id="stage">{}</pre>
    <script>
        (function() {{
            const frames = {};
            const delays = {};
            const shouldLoop = {};
            const stage = document.getElementById('stage');
            if (frames.length <= 1) return;
            let idx = 0, paused = false, timer = null;
            function step() {{
                if (paused) return;
                idx += 1;
                if (idx >= frames.length) {{
                    if (!shouldLoop) return;
                    idx = 0;
                }}
                stage.innerHTML = frames[idx];
                timer = setTimeout(step, delays[idx]);
            }}
            function toggle() {{
                paused = !paused;
                if (paused) {{ clearTimeout(timer); }}
                else {{ timer = setTimeout(step, delays[idx]); }}
            }}
            stage.addEventListener('click', toggle);
            window.addEventListener('keydown', function(e) {{
                if (e.code === 'Space') {{ e.preventDefault(); toggle(); }}
            }});
            timer = setTimeout(step, delays[0]);
        }})();
    </script>
</body>
</html>"##,
        font_face,
        bg_color,
        fg_color,
        safe_font_family,
        fallback_family,
        font_size_pt,
        initial_frame,
        frames_json,
        delays_json,
        loop_js
    )
}

fn push_json_string(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::gif::GifEncoder;
    use image::{Delay, Frame, Rgba, RgbaImage};

    #[test]
    fn decodes_synthetic_multiframe_gif() {
        let mut buf = Vec::new();
        {
            let mut enc = GifEncoder::new(&mut buf);
            let f1 = Frame::from_parts(
                RgbaImage::from_pixel(8, 8, Rgba([10, 20, 30, 255])),
                0,
                0,
                Delay::from_numer_denom_ms(60, 1),
            );
            let f2 = Frame::from_parts(
                RgbaImage::from_pixel(8, 8, Rgba([200, 210, 220, 255])),
                0,
                0,
                Delay::from_numer_denom_ms(120, 1),
            );
            enc.encode_frame(f1).unwrap();
            enc.encode_frame(f2).unwrap();
        }

        let decoded = decode_gif_frames(&buf).unwrap();
        assert_eq!(decoded.len(), 2);
        assert_eq!(decoded[0].1, 60);
        assert_eq!(decoded[1].1, 120);
    }

    #[test]
    fn animated_html_escapes_script_closing_tags() {
        let frames = vec![
            AnimationFrame {
                body: "</script><span>A</span>".to_string(),
                delay_ms: 80,
            },
            AnimationFrame {
                body: "<span>B</span>".to_string(),
                delay_ms: 80,
            },
        ];
        let html = format_animated_html(
            &frames,
            &[],
            "TestFont",
            false,
            12.0,
            false,
            LayoutMode::Mono,
            true,
        );
        assert!(html.contains("\\u003c/script\\u003e"));
        assert!(html.contains("const delays = [80,80];"));
    }

    fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
        let mut crc: u32 = 0xFFFF_FFFF;
        for &b in chunk_type.iter().chain(data.iter()) {
            crc ^= b as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(data);
        out.extend_from_slice(&png_crc32(chunk_type, data).to_be_bytes());
    }

    fn extract_png_chunk(png: &[u8], target: &[u8; 4]) -> Vec<u8> {
        let mut pos = 8usize;
        let mut out = Vec::new();
        while pos + 12 <= png.len() {
            let len = u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
            let ty = &png[pos + 4..pos + 8];
            let data = &png[pos + 8..pos + 8 + len];
            if ty == target {
                out.extend_from_slice(data);
            }
            pos += 12 + len;
        }
        out
    }

    #[test]
    fn decodes_synthetic_multiframe_apng_and_static_png_fallback() {
        let mut png_a = Vec::new();
        DynamicImage::ImageRgba8(RgbaImage::from_pixel(4, 4, Rgba([20, 40, 60, 255])))
            .write_to(&mut Cursor::new(&mut png_a), ImageFormat::Png)
            .unwrap();
        let mut png_b = Vec::new();
        DynamicImage::ImageRgba8(RgbaImage::from_pixel(4, 4, Rgba([200, 180, 160, 255])))
            .write_to(&mut Cursor::new(&mut png_b), ImageFormat::Png)
            .unwrap();

        // Static PNG falls back to single frame
        let static_frames = decode_animation_frames(&png_a).unwrap();
        assert_eq!(static_frames.len(), 1);
        assert_eq!(static_frames[0].1, 100);

        // Assemble a valid 2-frame APNG
        let ihdr = extract_png_chunk(&png_a, b"IHDR");
        let idat_a = extract_png_chunk(&png_a, b"IDAT");
        let idat_b = extract_png_chunk(&png_b, b"IDAT");

        let mut apng = Vec::from(&[137u8, 80, 78, 71, 13, 10, 26, 10][..]);
        push_png_chunk(&mut apng, b"IHDR", &ihdr);

        let mut actl = Vec::new();
        actl.extend_from_slice(&2u32.to_be_bytes()); // num_frames
        actl.extend_from_slice(&0u32.to_be_bytes()); // num_plays (infinite)
        push_png_chunk(&mut apng, b"acTL", &actl);

        let make_fctl = |seq: u32, delay_ms: u16| {
            let mut b = Vec::with_capacity(26);
            b.extend_from_slice(&seq.to_be_bytes());
            b.extend_from_slice(&4u32.to_be_bytes()); // width
            b.extend_from_slice(&4u32.to_be_bytes()); // height
            b.extend_from_slice(&0u32.to_be_bytes()); // x_offset
            b.extend_from_slice(&0u32.to_be_bytes()); // y_offset
            b.extend_from_slice(&delay_ms.to_be_bytes());
            b.extend_from_slice(&1000u16.to_be_bytes()); // delay_den
            b.push(0); // dispose_op
            b.push(0); // blend_op
            b
        };

        push_png_chunk(&mut apng, b"fcTL", &make_fctl(0, 70));
        push_png_chunk(&mut apng, b"IDAT", &idat_a);
        push_png_chunk(&mut apng, b"fcTL", &make_fctl(1, 90));

        let mut fdat = Vec::with_capacity(4 + idat_b.len());
        fdat.extend_from_slice(&2u32.to_be_bytes()); // seq = 2
        fdat.extend_from_slice(&idat_b);
        push_png_chunk(&mut apng, b"fdAT", &fdat);
        push_png_chunk(&mut apng, b"IEND", &[]);

        let frames = decode_animation_frames(&apng).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].1, 70);
        assert_eq!(frames[1].1, 90);
        assert_eq!(frames[0].0.to_rgba8().get_pixel(0, 0).0, [20, 40, 60, 255]);
        assert_eq!(frames[1].0.to_rgba8().get_pixel(0, 0).0, [200, 180, 160, 255]);
    }
}
