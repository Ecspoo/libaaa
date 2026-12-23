/// Coloring strategy applied to matched glyphs when color output is enabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ColorMode {
    /// Preserves perceptual hue & chroma in Oklab space and compensates perceptual
    /// lightness `L` by the glyph's relative ink density so perceived brightness matches
    /// the original tile without hue drift or double-darkening.
    #[default]
    Compensated,
    /// Preserves (H, S) with V = 1.0 (or dark ink when inverted), letting glyph ink
    /// density carry 100% of luminance.
    ConstantValue,
    /// Uses the tile's linear-space average RGB color directly.
    Original,
}

use std::sync::OnceLock;

static SRGB_TO_LINEAR_LUT: OnceLock<[f32; 256]> = OnceLock::new();

#[inline]
fn srgb_lut() -> &'static [f32; 256] {
    SRGB_TO_LINEAR_LUT.get_or_init(|| {
        let mut lut = [0.0f32; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let s = i as f32 / 255.0;
            *slot = if s <= 0.04045 {
                s / 12.92
            } else {
                ((s + 0.055) / 1.055).powf(2.4)
            };
        }
        lut
    })
}

/// Converts an 8-bit sRGB channel `[0, 255]` to linear light `[0.0, 1.0]`.
#[inline(always)]
pub fn srgb_to_linear(c: u8) -> f32 {
    srgb_lut()[c as usize]
}

/// Converts a linear light channel `[0.0, 1.0]` back to 8-bit sRGB `[0, 255]`.
#[inline]
pub fn linear_to_srgb(l: f32) -> u8 {
    let l = if l.is_finite() { l.clamp(0.0, 1.0) } else { 0.0 };
    let s = if l <= 0.0031308 {
        12.92 * l
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

/// Converts linear sRGB `(r, g, b)` in `[0.0, 1.0]` to Oklab `(L, a, b)`.
/// Reference: Björn Ottosson, "A perceptual color space for image processing" (2020).
#[inline]
pub fn linear_rgb_to_oklab(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let l = (0.412_221_5 * r + 0.536_332_5 * g + 0.051_446 * b).max(0.0);
    let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_397 * b).max(0.0);
    let s = (0.088_302_5 * r + 0.281_718_8 * g + 0.629_978_7 * b).max(0.0);

    let l_ = l.cbrt();
    let m_ = m.cbrt();
    let s_ = s.cbrt();

    (
        0.210_454_3 * l_ + 0.793_617_8 * m_ - 0.004_072_1 * s_,
        1.977_998_5 * l_ - 2.428_592_2 * m_ + 0.450_593_7 * s_,
        0.025_904 * l_ + 0.782_771_8 * m_ - 0.808_675_8 * s_,
    )
}

/// Converts Oklab `(L, a, b)` back to linear sRGB `(r, g, b)` (clamped to gamut).
#[inline]
pub fn oklab_to_linear_rgb(cap_l: f32, a: f32, b: f32) -> (f32, f32, f32) {
    let l_ = cap_l + 0.396_337_8 * a + 0.215_803_8 * b;
    let m_ = cap_l - 0.105_561_3 * a - 0.063_854_2 * b;
    let s_ = cap_l - 0.089_484_2 * a - 1.291_485_5 * b;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    let r = (4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_9 * s).clamp(0.0, 1.0);
    let g = (-1.268_438 * l + 2.609_757_4 * m - 0.341_319_4 * s).clamp(0.0, 1.0);
    let bl = (-0.004_196_1 * l - 0.703_418_6 * m + 1.707_614_7 * s).clamp(0.0, 1.0);
    (r, g, bl)
}

/// Converts RGB color space to HSV color space.
/// Inputs r, g, b are in [0, 255] range.
/// Output h is in [0, 360) range, s and v are in [0.0, 1.0] range.
pub fn rgb_to_hsv(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
    let r = r as f32 / 255.0;
    let g = g as f32 / 255.0;
    let b = b as f32 / 255.0;

    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let delta = max - min;

    let h = if delta == 0.0 {
        0.0
    } else if max == r {
        60.0 * (((g - b) / delta) % 6.0)
    } else if max == g {
        60.0 * (((b - r) / delta) + 2.0)
    } else {
        60.0 * (((r - g) / delta) + 4.0)
    };

    let h = h.rem_euclid(360.0);
    let s = if max == 0.0 { 0.0 } else { delta / max };
    let v = max;

    (h, s, v)
}

/// Converts HSV color space back to RGB color space.
/// Inputs: h is wrapped to [0, 360), s and v are clamped to [0.0, 1.0].
/// Outputs r, g, b are in [0, 255] range.
pub fn hsv_to_rgb(h: f32, s: f32, v: f32) -> (u8, u8, u8) {
    let h = if h.is_finite() { h.rem_euclid(360.0) } else { 0.0 };
    let s = if s.is_finite() { s.clamp(0.0, 1.0) } else { 0.0 };
    let v = if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };

    let c = v * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;

    let (r_prime, g_prime, b_prime) = if (0.0..60.0).contains(&h) {
        (c, x, 0.0)
    } else if (60.0..120.0).contains(&h) {
        (x, c, 0.0)
    } else if (120.0..180.0).contains(&h) {
        (0.0, c, x)
    } else if (180.0..240.0).contains(&h) {
        (0.0, x, c)
    } else if (240.0..300.0).contains(&h) {
        (x, 0.0, c)
    } else {
        (c, 0.0, x)
    };

    (
        ((r_prime + m) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((g_prime + m) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((b_prime + m) * 255.0).round().clamp(0.0, 255.0) as u8,
    )
}

/// Computes the foreground RGB color for a glyph cell based on the chosen `ColorMode`.
/// `rel_density` is the matched glyph's normalized density in `[0.0, 1.0]`.
pub fn apply_color_mode(
    avg_r: u8,
    avg_g: u8,
    avg_b: u8,
    rel_density: f32,
    mode: ColorMode,
    invert: bool,
) -> (u8, u8, u8) {
    match mode {
        ColorMode::Original => (avg_r, avg_g, avg_b),
        ColorMode::ConstantValue => {
            let (h, s, _) = rgb_to_hsv(avg_r, avg_g, avg_b);
            let target_v = if invert { 0.35 } else { 1.0 };
            hsv_to_rgb(h, s, target_v)
        }
        ColorMode::Compensated => {
            if invert {
                // On a light background, keep original hue & perceptual lightness
                return (avg_r, avg_g, avg_b);
            }
            let d = rel_density.clamp(0.0, 1.0);
            if d <= 1e-4 {
                return (0, 0, 0);
            }
            // Perceptual Oklab lightness compensation:
            // Effective linear luminance of a glyph on black is roughly `d * Y_fg`,
            // which in Oklab L (approx Y^(1/3)) corresponds to `d^(1/3) * L_fg`.
            // Dividing L by `d^(1/3)` boosts foreground lightness perceptually without
            // distorting hue or over-brightening dark shadows.
            let lr = srgb_to_linear(avg_r);
            let lg = srgb_to_linear(avg_g);
            let lb = srgb_to_linear(avg_b);
            let (cap_l, a, b) = linear_rgb_to_oklab(lr, lg, lb);

            let boost = (1.0 / d.cbrt()).min(1.6);
            let target_l = (cap_l * boost).clamp(0.0, 1.0);
            // Scale chroma proportionally with lightness gain to stay within sRGB gamut cleanly
            let chroma_scale = if cap_l > 1e-4 {
                (target_l / cap_l).min(1.35)
            } else {
                1.0
            };
            let (out_r, out_g, out_b) =
                oklab_to_linear_rgb(target_l, a * chroma_scale, b * chroma_scale);
            (
                linear_to_srgb(out_r),
                linear_to_srgb(out_g),
                linear_to_srgb(out_b),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb_hsv_roundtrip() {
        let samples = [
            (0, 0, 0),
            (255, 255, 255),
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (220, 140, 115),
            (42, 128, 210),
        ];
        for (r, g, b) in samples {
            let (h, s, v) = rgb_to_hsv(r, g, b);
            let (rr, gg, bb) = hsv_to_rgb(h, s, v);
            assert!((r as i16 - rr as i16).abs() <= 1);
            assert!((g as i16 - gg as i16).abs() <= 1);
            assert!((b as i16 - bb as i16).abs() <= 1);
        }
    }

    #[test]
    fn srgb_oklab_roundtrip() {
        let samples = [
            (0, 0, 0),
            (255, 255, 255),
            (220, 140, 115),
            (42, 128, 210),
            (180, 40, 200),
        ];
        for (r, g, b) in samples {
            let (l, a, bk) = linear_rgb_to_oklab(
                srgb_to_linear(r),
                srgb_to_linear(g),
                srgb_to_linear(b),
            );
            let (lr, lg, lb) = oklab_to_linear_rgb(l, a, bk);
            let (rr, gg, bb) = (linear_to_srgb(lr), linear_to_srgb(lg), linear_to_srgb(lb));
            assert!((r as i16 - rr as i16).abs() <= 1);
            assert!((g as i16 - gg as i16).abs() <= 1);
            assert!((b as i16 - bb as i16).abs() <= 1);
        }
    }

    #[test]
    fn hsv_clamps_out_of_range_inputs() {
        assert_eq!(hsv_to_rgb(-60.0, 1.5, 2.0), (255, 0, 255));
        assert_eq!(hsv_to_rgb(720.0, -0.5, 0.5), (128, 128, 128));
    }

    #[test]
    fn compensated_color_does_not_crush_highlights() {
        let (r, g, b) = apply_color_mode(220, 140, 115, 1.0, ColorMode::Compensated, false);
        assert!((r as i16 - 220).abs() <= 2);
        assert!((g as i16 - 140).abs() <= 2);
        assert!((b as i16 - 115).abs() <= 2);

        // Midtone matched to half-density glyph boosts perceptual lightness
        let (r2, _, _) = apply_color_mode(128, 64, 64, 0.5, ColorMode::Compensated, false);
        assert!(r2 > 165);
    }
}
