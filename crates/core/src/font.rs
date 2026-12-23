use fontdue::{Font, FontSettings};
use std::collections::HashSet;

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
}

impl FontManager {
    /// Loads font face from raw bytes.
    pub fn new(font_data: &[u8]) -> Result<Self, &'static str> {
        let font = Font::from_bytes(font_data, FontSettings::default())?;
        Ok(Self { font })
    }

    /// Checks if the loaded font is functionally monospaced.
    pub fn is_monospace(&self) -> bool {
        let metrics_i = self.font.metrics('i', 12.0);
        let metrics_w = self.font.metrics('W', 12.0);

        (metrics_i.advance_width - metrics_w.advance_width).abs() < f32::EPSILON
    }

    /// Rasterizes all non-control, non-PUA, non-zero-width Unicode characters in the font face.
    pub fn rasterize_all_chars(&self, font_size: f32, dpi: f32) -> Result<Vec<RasterizedGlyph>, String> {
        self.rasterize_filtered(font_size, dpi, None, None)
    }

    /// Rasterizes characters in the font face, applying optional whitelist/blacklist BEFORE rasterizing.
    /// Skips control characters, Private Use Area codepoints, and zero-width glyphs (e.g. combining marks).
    pub fn rasterize_filtered(
        &self,
        font_size: f32,
        dpi: f32,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
    ) -> Result<Vec<RasterizedGlyph>, String> {
        if !font_size.is_finite() || font_size <= 0.0 {
            return Err(format!("Invalid font_size: {}", font_size));
        }
        if !dpi.is_finite() || dpi <= 0.0 {
            return Err(format!("Invalid dpi: {}", dpi));
        }

        // Core conversion formula: px = pt * (dpi / 72)
        let px = font_size * (dpi / 72.0);

        let line_metrics = self
            .font
            .horizontal_line_metrics(px)
            .ok_or_else(|| "Failed to retrieve horizontal line metrics from font".to_string())?;

        // Calculate unified cell height: ascent - descent + line_gap
        // Using round() instead of ceil() matches the layout engines of Figma/Blink
        let cell_height = (line_metrics.ascent - line_metrics.descent + line_metrics.line_gap)
            .round()
            .max(1.0) as usize;

        // Determine baseline anchor within the cell
        let baseline_y = line_metrics.ascent + (line_metrics.line_gap / 2.0);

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
