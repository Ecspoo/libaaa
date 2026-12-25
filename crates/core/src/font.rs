use fontdue::{Font, FontSettings};
use std::collections::HashSet;
use ttf_parser::Face;

/// Strategy used to compute the vertical line height (`cell_height`) from font metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LineHeightMode {
    /// Always uses `hhea` horizontal line metrics via `fontdue` (`round(ascent - descent + line_gap)`).
    /// Default mode, matching macOS CoreText and preserving full backwards compatibility.
    #[default]
    Hhea,
    /// Follows OpenType `OS/2.fsSelection` bit 7 (`USE_TYPO_METRICS`): uses `OS/2` typographic
    /// metrics (`sTypoAscender - sTypoDescender + sTypoLineGap`) when the flag is set, and falls
    /// back to `hhea` otherwise (matching modern OpenType spec and Figma's cross-platform behavior).
    Typo,
    /// Follows Windows DirectWrite `line-height: normal`: uses `OS/2` typographic metrics when
    /// `USE_TYPO_METRICS` is set, and `OS/2` Windows metrics (`usWinAscent + usWinDescent`)
    /// otherwise, falling back to `hhea` if no valid `OS/2` table is present.
    Win,
}

#[derive(Debug, Clone, Copy)]
struct Os2LineMetrics {
    upem: u16,
    use_typo_metrics: bool,
    typo_ascender: i16,
    typo_descender: i16,
    typo_line_gap: i16,
    win_ascender: i16,
    win_descender: i16,
}

impl Os2LineMetrics {
    fn from_font_data(font_data: &[u8]) -> Option<Self> {
        let face = Face::from_slice(font_data, 0).ok()?;
        let upem = face.units_per_em();
        if upem == 0 {
            return None;
        }
        let os2 = face.tables().os2?;
        Some(Self {
            upem,
            use_typo_metrics: os2.use_typographic_metrics(),
            typo_ascender: os2.typographic_ascender(),
            typo_descender: os2.typographic_descender(),
            typo_line_gap: os2.typographic_line_gap(),
            win_ascender: os2.windows_ascender(),
            win_descender: os2.windows_descender(),
        })
    }

    fn scaled_typo(&self, px: f32) -> Option<(f32, f32, f32)> {
        if (self.typo_ascender as i32 - self.typo_descender as i32) <= 0 {
            return None;
        }
        let scale = px / self.upem as f32;
        Some((
            self.typo_ascender as f32 * scale,
            self.typo_descender as f32 * scale,
            self.typo_line_gap as f32 * scale,
        ))
    }

    fn scaled_win(&self, px: f32) -> Option<(f32, f32, f32)> {
        if (self.win_ascender as i32 - self.win_descender as i32) <= 0 {
            return None;
        }
        let scale = px / self.upem as f32;
        Some((
            self.win_ascender as f32 * scale,
            self.win_descender as f32 * scale,
            0.0,
        ))
    }
}

pub struct RasterizedGlyph {
    pub character: char,
    pub width: usize,
    pub height: usize,
    /// Exact sub-pixel horizontal advance width at the requested font size and DPI.
    pub advance_width: f32,
    pub bitmap: Vec<u8>,
}

impl RasterizedGlyph {
    /// Visualizes the glyph's rasterized bitmap using Unicode Block Elements wrapped in borders.
    pub fn to_visual_string(&self) -> String {
        let mut output = String::new();

        output.push('┌');
        for _ in 0..self.width {
            output.push('─');
            output.push('─');
        }
        output.push('┐');
        output.push('\n');

        for row in 0..self.height {
            output.push('│');
            for col in 0..self.width {
                let pixel = self.bitmap[row * self.width + col];
                let c = match pixel {
                    0..=31 => ' ',
                    32..=95 => '░',
                    96..=159 => '▒',
                    160..=223 => '▓',
                    _ => '█',
                };
                output.push(c);
                output.push(c);
            }
            output.push('│');
            output.push('\n');
        }

        output.push('└');
        for _ in 0..self.width {
            output.push('─');
            output.push('─');
        }
        output.push('┘');
        output.push('\n');

        output
    }
}

pub struct FontManager {
    pub font: Font,
    os2_metrics: Option<Os2LineMetrics>,
}

impl FontManager {
    /// Loads font face from raw bytes.
    pub fn new(font_data: &[u8]) -> Result<Self, &'static str> {
        let font = Font::from_bytes(font_data, FontSettings::default())?;
        let os2_metrics = Os2LineMetrics::from_font_data(font_data);
        Ok(Self { font, os2_metrics })
    }

    /// Checks if the loaded font is functionally monospaced.
    pub fn is_monospace(&self) -> bool {
        let metrics_i = self.font.metrics('i', 12.0);
        let metrics_w = self.font.metrics('W', 12.0);

        (metrics_i.advance_width - metrics_w.advance_width).abs() < f32::EPSILON
    }

    /// Resolves `(cell_height, baseline_y)` in pixels for the given pixel font size,
    /// `LineHeightMode`, and optional explicit host `line_height_px` override.
    pub fn resolve_line_metrics(
        &self,
        px: f32,
        mode: LineHeightMode,
        line_height_px: Option<f32>,
    ) -> Result<(usize, f32), String> {
        let hhea = self
            .font
            .horizontal_line_metrics(px)
            .ok_or_else(|| "Failed to retrieve horizontal line metrics from font".to_string())?;
        let hhea_tuple = (hhea.ascent, hhea.descent, hhea.line_gap);

        let (ascent, descent, line_gap) = match mode {
            LineHeightMode::Hhea => hhea_tuple,
            LineHeightMode::Typo => match self.os2_metrics {
                Some(om) if om.use_typo_metrics => om.scaled_typo(px).unwrap_or(hhea_tuple),
                _ => hhea_tuple,
            },
            LineHeightMode::Win => match self.os2_metrics {
                Some(om) if om.use_typo_metrics => om.scaled_typo(px).unwrap_or(hhea_tuple),
                Some(om) => om.scaled_win(px).unwrap_or(hhea_tuple),
                None => hhea_tuple,
            },
        };

        if let Some(custom_lh) = line_height_px {
            if !custom_lh.is_finite() || custom_lh <= 0.0 {
                return Err(format!("Invalid line_height_px: {}", custom_lh));
            }
            let cell_height = custom_lh.round().max(1.0) as usize;
            let baseline_y = ascent + (cell_height as f32 - (ascent - descent)) * 0.5;
            return Ok((cell_height, baseline_y));
        }

        // Using round() instead of ceil() matches the layout engines of Figma/Blink
        let cell_height = (ascent - descent + line_gap).round().max(1.0) as usize;
        let baseline_y = ascent + (line_gap * 0.5);
        Ok((cell_height, baseline_y))
    }

    /// Rasterizes all non-control, non-PUA, non-zero-width Unicode characters in the font face.
    pub fn rasterize_all_chars(&self, font_size: f32, dpi: f32) -> Result<Vec<RasterizedGlyph>, String> {
        self.rasterize_filtered(font_size, dpi, None, None)
    }

    /// Rasterizes characters in the font face using default `Hhea` line metrics, applying
    /// optional whitelist/blacklist BEFORE rasterizing.
    /// Skips control characters, Private Use Area codepoints, and zero-width glyphs (e.g. combining marks).
    pub fn rasterize_filtered(
        &self,
        font_size: f32,
        dpi: f32,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
    ) -> Result<Vec<RasterizedGlyph>, String> {
        self.rasterize_with_line_height(
            font_size,
            dpi,
            whitelist,
            blacklist,
            LineHeightMode::Hhea,
            None,
        )
    }

    /// Rasterizes filtered characters using the specified `LineHeightMode` and optional explicit
    /// `line_height_px` override.
    pub fn rasterize_with_line_height(
        &self,
        font_size: f32,
        dpi: f32,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
        line_height_mode: LineHeightMode,
        line_height_px: Option<f32>,
    ) -> Result<Vec<RasterizedGlyph>, String> {
        if !font_size.is_finite() || font_size <= 0.0 {
            return Err(format!("Invalid font_size: {}", font_size));
        }
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(format!("Invalid dpi: {}", dpi));
        }

        // Core conversion formula: px = pt * (dpi / 72)
        let px = font_size * (dpi / 72.0);
        let (cell_height, baseline_y) =
            self.resolve_line_metrics(px, line_height_mode, line_height_px)?;

        let whitelist_set: Option<HashSet<char>> = whitelist.map(|s| s.chars().collect());
        let blacklist_set: Option<HashSet<char>> = blacklist.map(|s| s.chars().collect());

        // Sort characters deterministically so iteration order never depends on HashMap randomization
        let mut chars: Vec<char> = self
            .font
            .chars()
            .keys()
            .copied()
            .filter(|&c| {
                let u = c as u32;
                let valid_range = !c.is_control()
                    && !(0xE000..=0xF8FF).contains(&u)      // Private Use Area (PUA)
                    && !(0xF0000..=0xFFFFD).contains(&u)    // PUA Plane 15
                    && !(0x100000..=0x10FFFD).contains(&u); // PUA Plane 16
                if !valid_range {
                    return false;
                }
                if let Some(ref ws) = whitelist_set {
                    if !ws.contains(&c) {
                        return false;
                    }
                }
                if let Some(ref bs) = blacklist_set {
                    if bs.contains(&c) {
                        return false;
                    }
                }
                true
            })
            .collect();
        chars.sort_unstable();

        let mut glyphs = Vec::with_capacity(chars.len());
        for c in chars {
            let (metrics, bitmap) = self.font.rasterize(c, px);

            let cell_width = metrics.advance_width.ceil() as usize;
            if cell_width == 0 {
                // Skip zero-width combining marks / invisible format chars
                continue;
            }

            let mut full_cell = vec![0u8; cell_width * cell_height];

            let glyph_left = metrics.xmin;
            // Translate glyph top coordinate from baseline relative to cell top-left
            let glyph_top = (baseline_y - (metrics.ymin as f32 + metrics.height as f32)).round() as i32;

            for row in 0..metrics.height {
                for col in 0..metrics.width {
                    let target_y = glyph_top + row as i32;
                    let target_x = glyph_left + col as i32;

                    if target_y >= 0
                        && target_y < cell_height as i32
                        && target_x >= 0
                        && target_x < cell_width as i32
                    {
                        let cell_idx = (target_y as usize * cell_width) + target_x as usize;
                        let bitmap_idx = row * metrics.width + col;
                        full_cell[cell_idx] = bitmap[bitmap_idx];
                    }
                }
            }

            glyphs.push(RasterizedGlyph {
                character: c,
                width: cell_width,
                height: cell_height,
                advance_width: metrics.advance_width,
                bitmap: full_cell,
            });
        }

        Ok(glyphs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn load_bundled_inter() -> Vec<u8> {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../web/fonts/Inter-Regular.ttf");
        std::fs::read(&p).expect("bundled Inter-Regular.ttf should exist")
    }

    #[test]
    fn resolve_line_metrics_supports_hhea_typo_and_custom_override() {
        let bytes = load_bundled_inter();
        let mgr = FontManager::new(&bytes).unwrap();

        let (h_hhea, b_hhea) = mgr
            .resolve_line_metrics(12.0, LineHeightMode::Hhea, None)
            .unwrap();
        let (h_typo, _b_typo) = mgr
            .resolve_line_metrics(12.0, LineHeightMode::Typo, None)
            .unwrap();
        // Inter v3.19 has matching hhea & OS/2 sTypo metrics (~14.52px -> 15)
        assert_eq!(h_hhea, 15);
        assert_eq!(h_typo, 15);
        assert!(b_hhea > 0.0 && b_hhea < h_hhea as f32);

        // Explicit host line_height_px overrides cell_height and shifts baseline symmetrically
        let (h_tight, b_tight) = mgr
            .resolve_line_metrics(12.0, LineHeightMode::Hhea, Some(12.0))
            .unwrap();
        let (h_loose, b_loose) = mgr
            .resolve_line_metrics(12.0, LineHeightMode::Hhea, Some(22.0))
            .unwrap();
        assert_eq!(h_tight, 12);
        assert_eq!(h_loose, 22);
        // Increasing cell height by 10px moves centered baseline down by exactly 5px
        assert!(((b_loose - b_tight) - 5.0).abs() < 1e-4);

        assert!(mgr
            .resolve_line_metrics(12.0, LineHeightMode::Hhea, Some(0.0))
            .is_err());
        assert!(mgr
            .resolve_line_metrics(12.0, LineHeightMode::Hhea, Some(-4.0))
            .is_err());
        assert!(mgr
            .resolve_line_metrics(12.0, LineHeightMode::Hhea, Some(f32::NAN))
            .is_err());
    }

    #[test]
    fn win_line_height_mode_uses_windows_metrics_when_use_typo_metrics_is_false() {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../web/fonts/IBMPlexSerif-Regular.ttf");
        let bytes = std::fs::read(&p).expect("bundled IBMPlexSerif-Regular.ttf should exist");
        let mgr = FontManager::new(&bytes).unwrap();

        // IBM Plex Serif has use_typographic_metrics == false:
        // hhea/typo -> ~15.60px (16), win (usWinAscent + usWinDescent) -> ~17.23px (17)
        let (h_hhea, _) = mgr
            .resolve_line_metrics(12.0, LineHeightMode::Hhea, None)
            .unwrap();
        let (h_typo, _) = mgr
            .resolve_line_metrics(12.0, LineHeightMode::Typo, None)
            .unwrap();
        let (h_win, _) = mgr
            .resolve_line_metrics(12.0, LineHeightMode::Win, None)
            .unwrap();
        assert_eq!(h_hhea, 16);
        assert_eq!(h_typo, 16);
        assert_eq!(h_win, 17);
    }
}
