/// Weights applied to each feature group inside the 20D vector so unweighted Euclidean
/// distance in the KD-Tree reflects balanced perceptual importance.
pub const WEIGHT_SPATIAL: f32 = 1.0;
pub const WEIGHT_HOG: f32 = 1.5;
pub const WEIGHT_CENTROID: f32 = 0.5;
pub const WEIGHT_SHARPNESS: f32 = 0.6;
pub const WEIGHT_DENSITY: f32 = 1.5;

/// Extracted 20-dimensional coarse structural signature paired with an `8x8` PSF-blurred
/// raster template (used for Stage-2 fine re-ranking and dual-color masking) and raw ink density.
#[derive(Debug, Clone, Copy)]
pub struct FeatureSignature {
    pub vector: [f32; 20],
    /// Compact 8x8 lightly PSF-blurred intensity map in `[0.0, 1.0]` for Stage-2 re-ranking.
    pub raster_8x8: [f32; 64],
    pub raw_density: f32,
}

pub struct FeatureExtractor {
    pub target_size: (u32, u32),
    grid_size: (u32, u32),
}

impl FeatureExtractor {
    pub fn new(width: u32, height: u32) -> Self {
        // Choose an aspect-appropriate canonical grid whose dimensions are divisible by (8, 8)
        // and whose area fits within our 1024-element stack buffer:
        // - Narrow proportional glyphs (aspect < 1:3, e.g. 'i', 'l', '.') -> 8x32
        // - Square / wide glyphs (aspect >= 3:4, e.g. CJK, 'W', 'M')      -> 24x24
        // - Standard monospace glyphs (e.g. 1:2)                          -> 16x32
        let grid_size = if width > 0 && height > 0 && width * 3 < height {
            (8, 32)
        } else if width > 0 && height > 0 && width * 4 >= height * 3 {
            (24, 24)
        } else {
            (16, 32)
        };
        Self {
            target_size: (width, height),
            grid_size,
        }
    }

    /// Returns the internal canonical grid dimensions `(grid_w, grid_h)` used for extraction.
    pub fn grid_size(&self) -> (u32, u32) {
        self.grid_size
    }

    /// Extracts a 20D structural signature and 8x8 blurred raster template from raw grayscale bytes
    /// using zero-allocation bilinear resampling into a stack buffer.
    pub fn extract_signature(&self, width: u32, height: u32, data: &[u8]) -> FeatureSignature {
        if width == 0
            || height == 0
            || data.len() < (width as usize).saturating_mul(height as usize)
        {
            return empty_signature();
        }
        self.extract_from_sampler(width, height, |x, y| {
            data[y as usize * width as usize + x as usize] as f32 / 255.0
        })
    }

    /// Extracts a signature directly from a rectangular sub-region `(x0, y0, width, height)`
    /// of a larger grayscale buffer (`stride` bytes per row) with zero intermediate copies.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_from_strided(
        &self,
        buf: &[u8],
        stride: usize,
        x0: usize,
        y0: usize,
        width: u32,
        height: u32,
        luma_bias: f32,
    ) -> FeatureSignature {
        if width == 0 || height == 0 || stride == 0 {
            return empty_signature();
        }
        self.extract_from_sampler(width, height, |x, y| {
            let v = buf[(y0 + y as usize) * stride + (x0 + x as usize)] as f32 / 255.0;
            (v + luma_bias).clamp(0.0, 1.0)
        })
    }

    fn extract_from_sampler<F>(&self, src_w: u32, src_h: u32, sample: F) -> FeatureSignature
    where
        F: Fn(u32, u32) -> f32,
    {
        let (gw, gh) = self.grid_size;
        let gw_usize = gw as usize;
        let gh_usize = gh as usize;

        // 1. Zero-allocation bilinear resample into stack buffer `[f32; 1024]`
        let mut buf = [0.0f32; 1024];
        if src_w == gw && src_h == gh {
            for y in 0..gh {
                let row_off = y as usize * gw_usize;
                for x in 0..gw {
                    buf[row_off + x as usize] = sample(x, y);
                }
            }
        } else {
            let scale_x = src_w as f32 / gw as f32;
            let scale_y = src_h as f32 / gh as f32;
            let max_sx = src_w - 1;
            let max_sy = src_h - 1;

            for y in 0..gh {
                let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_sy as f32);
                let y0 = fy.floor() as u32;
                let y1 = (y0 + 1).min(max_sy);
                let wy = fy - y0 as f32;
                let inv_wy = 1.0 - wy;
                let row_off = y as usize * gw_usize;

                for x in 0..gw {
                    let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_sx as f32);
                    let x0 = fx.floor() as u32;
                    let x1 = (x0 + 1).min(max_sx);
                    let wx = fx - x0 as f32;
                    let inv_wx = 1.0 - wx;

                    let v00 = sample(x0, y0);
                    let v10 = sample(x1, y0);
                    let v01 = sample(x0, y1);
                    let v11 = sample(x1, y1);

                    let top = v00 * inv_wx + v10 * wx;
                    let bot = v01 * inv_wx + v11 * wx;
                    buf[row_off + x as usize] = top * inv_wy + bot * wy;
                }
            }
        }

        let at = |y: usize, x: usize| -> f32 { buf[y * gw_usize + x] };
        let mut sig = [0.0f32; 20];

        // --- A. 2x4 Spatial Intensity Grid (Dims 0-7) ---
        let bx = gw_usize / 2;
        let by = gh_usize / 4;
        let block_area = (bx * by) as f32;
        let mut idx = 0;
        for gy in 0..4 {
            for gx in 0..2 {
                let mut sum = 0.0f32;
                for y in (gy * by)..((gy + 1) * by) {
                    for x in (gx * bx)..((gx + 1) * bx) {
                        sum += at(y, x);
                    }
                }
                sig[idx] = (sum / block_area) * WEIGHT_SPATIAL;
                idx += 1;
            }
        }

        // --- B. 8-Directional HOG with noise-damped normalization (Dims 8-15) ---
        let mut hog_bins = [0.0f32; 8];
        let mut total_magnitude = 0.0f32;
        let interior_pixels = ((gw_usize - 2) * (gh_usize - 2)) as f32;

        for y in 1..(gh_usize - 1) {
            for x in 1..(gw_usize - 1) {
                let gx = (at(y - 1, x + 1) + 2.0 * at(y, x + 1) + at(y + 1, x + 1))
                    - (at(y - 1, x - 1) + 2.0 * at(y, x - 1) + at(y + 1, x - 1));
                let gy = (at(y + 1, x - 1) + 2.0 * at(y + 1, x) + at(y + 1, x + 1))
                    - (at(y - 1, x - 1) + 2.0 * at(y - 1, x) + at(y - 1, x + 1));

                let mag = (gx * gx + gy * gy).sqrt();
                if mag > 0.01 {
                    let mut angle = gy.atan2(gx).to_degrees();
                    if angle < 0.0 {
                        angle += 180.0;
                    }
                    if angle >= 180.0 {
                        angle -= 180.0;
                    }
                    let bin = ((angle / 22.5).floor() as usize).min(7);
                    hog_bins[bin] += mag;
                    total_magnitude += mag;
                }
            }
        }

        let hog_damping = 0.02 * interior_pixels;
        let hog_denom = total_magnitude + hog_damping;
        for (i, bin_val) in hog_bins.iter().enumerate() {
            sig[8 + i] = (*bin_val / hog_denom) * WEIGHT_HOG;
        }

        // --- C1. Normalized Centroid X & Y (Dims 16-17) ---
        let mut total_mass = 0.0f32;
        let mut sum_x = 0.0f32;
        let mut sum_y = 0.0f32;
        for y in 0..gh_usize {
            let fy = y as f32 + 0.5;
            for x in 0..gw_usize {
                let val = at(y, x);
                total_mass += val;
                sum_x += (x as f32 + 0.5) * val;
                sum_y += fy * val;
            }
        }
        let (cx, cy) = if total_mass > 1e-4 {
            (
                (sum_x / (gw_usize as f32 * total_mass)).clamp(0.0, 1.0),
                (sum_y / (gh_usize as f32 * total_mass)).clamp(0.0, 1.0),
            )
        } else {
            (0.5, 0.5)
        };
        sig[16] = cx * WEIGHT_CENTROID;
        sig[17] = cy * WEIGHT_CENTROID;

        // --- C2. RMS Laplacian Sharpness (Dim 18) ---
        let mut lap_energy = 0.0f32;
        for y in 1..(gh_usize - 1) {
            for x in 1..(gw_usize - 1) {
                let lap = 4.0 * at(y, x)
                    - at(y - 1, x)
                    - at(y + 1, x)
                    - at(y, x - 1)
                    - at(y, x + 1);
                lap_energy += lap * lap;
            }
        }
        let rms_lap = (lap_energy / interior_pixels).sqrt();
        let norm_sharpness = (rms_lap / 2.0).clamp(0.0, 1.0);
        sig[18] = norm_sharpness * WEIGHT_SHARPNESS;

        // --- C3. Global Average Brightness / Stroke Density (Dim 19) ---
        let raw_density = total_mass / (gw_usize * gh_usize) as f32;
        sig[19] = raw_density * WEIGHT_DENSITY;

        // --- D. Compact 8x8 PSF-Blurred Raster Template (for Stage-2 Fine Re-ranking) ---
        // Every canonical grid (8x32, 16x32, 24x24) is evenly divisible by 8x8.
        let mut raw_8x8 = [0.0f32; 64];
        let step_x = gw_usize / 8;
        let step_y = gh_usize / 8;
        let cell_area = (step_x * step_y) as f32;
        for ry in 0..8 {
            for rx in 0..8 {
                let mut s = 0.0f32;
                for y in (ry * step_y)..((ry + 1) * step_y) {
                    for x in (rx * step_x)..((rx + 1) * step_x) {
                        s += at(y, x);
                    }
                }
                raw_8x8[ry * 8 + rx] = s / cell_area;
            }
        }
        let raster_8x8 = psf_blur_8x8(&raw_8x8);

        FeatureSignature {
            vector: sig,
            raster_8x8,
            raw_density,
        }
    }

    /// Normalizes glyph spatial intensity (Dims 0-7), global density (Dim 19), and the
    /// `8x8` raster template against the font library's maximum ink density so that glyphs
    /// span `[0, 1]` identically to natural image tiles.
    pub fn normalize_glyph_signature(sig: &mut FeatureSignature, max_density: f32) {
        if max_density <= 1e-4 {
            return;
        }
        for val in &mut sig.vector[0..8] {
            let unscaled = *val / WEIGHT_SPATIAL;
            *val = (unscaled / max_density).clamp(0.0, 1.0) * WEIGHT_SPATIAL;
        }
        let unscaled_density = sig.vector[19] / WEIGHT_DENSITY;
        sig.vector[19] = (unscaled_density / max_density).clamp(0.0, 1.0) * WEIGHT_DENSITY;

        for px in &mut sig.raster_8x8 {
            *px = (*px / max_density).clamp(0.0, 1.0);
        }
    }

    /// Computes scale-invariant Stage-2 raster RMSE in `[0.0, 1.0]` between a tile's `8x8`
    /// blurred raster and a candidate glyph's normalized `8x8` blurred raster.
    #[inline]
    pub fn raster_rmse(a: &[f32; 64], b: &[f32; 64]) -> f32 {
        let mut sq_sum = 0.0f32;
        for i in 0..64 {
            let d = a[i] - b[i];
            sq_sum += d * d;
        }
        (sq_sum / 64.0).sqrt()
    }
}

/// Applies a light 3x3 binomial PSF blur (`[1,2,1; 2,4,2; 1,2,1] / 16`) with edge clamping
/// so thin 1px anti-aliased strokes compare smoothly against natural image gradients.
fn psf_blur_8x8(src: &[f32; 64]) -> [f32; 64] {
    let mut dst = [0.0f32; 64];
    let get = |y: isize, x: isize| -> f32 {
        let cy = y.clamp(0, 7) as usize;
        let cx = x.clamp(0, 7) as usize;
        src[cy * 8 + cx]
    };
    for y in 0..8isize {
        for x in 0..8isize {
            let v = get(y - 1, x - 1)
                + 2.0 * get(y - 1, x)
                + get(y - 1, x + 1)
                + 2.0 * get(y, x - 1)
                + 4.0 * get(y, x)
                + 2.0 * get(y, x + 1)
                + get(y + 1, x - 1)
                + 2.0 * get(y + 1, x)
                + get(y + 1, x + 1);
            dst[y as usize * 8 + x as usize] = v / 16.0;
        }
    }
    dst
}

fn empty_signature() -> FeatureSignature {
    let mut vec = [0.0f32; 20];
    vec[16] = 0.5 * WEIGHT_CENTROID;
    vec[17] = 0.5 * WEIGHT_CENTROID;
    FeatureSignature {
        vector: vec,
        raster_8x8: [0.0; 64],
        raw_density: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_size_adapts_to_aspect_ratio() {
        let narrow = FeatureExtractor::new(4, 18);
        assert_eq!(narrow.grid_size(), (8, 32));

        let mono = FeatureExtractor::new(8, 16);
        assert_eq!(mono.grid_size(), (16, 32));

        let cjk = FeatureExtractor::new(16, 16);
        assert_eq!(cjk.grid_size(), (24, 24));
    }

    #[test]
    fn uniform_and_empty_blocks_have_exact_center_centroid() {
        let ext = FeatureExtractor::new(8, 16);

        let empty = ext.extract_signature(16, 32, &vec![0u8; 16 * 32]);
        assert!((empty.vector[16] / WEIGHT_CENTROID - 0.5).abs() < 1e-5);
        assert!((empty.vector[17] / WEIGHT_CENTROID - 0.5).abs() < 1e-5);
        assert_eq!(empty.raw_density, 0.0);

        let faint_uniform = ext.extract_signature(16, 32, &vec![5u8; 16 * 32]);
        assert!((faint_uniform.vector[16] / WEIGHT_CENTROID - 0.5).abs() < 1e-4);
        assert!((faint_uniform.vector[17] / WEIGHT_CENTROID - 0.5).abs() < 1e-4);

        let white = ext.extract_signature(16, 32, &vec![255u8; 16 * 32]);
        assert!((white.vector[16] / WEIGHT_CENTROID - 0.5).abs() < 1e-4);
        assert!((white.vector[17] / WEIGHT_CENTROID - 0.5).abs() < 1e-4);
        assert!((white.raw_density - 1.0).abs() < 1e-5);
        assert!((white.raster_8x8[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn centroid_tracks_directional_mass() {
        let ext = FeatureExtractor::new(8, 16);
        let mut left_only = vec![0u8; 16 * 32];
        for y in 0..32 {
            for x in 0..8 {
                left_only[y * 16 + x] = 255;
            }
        }
        let sig = ext.extract_signature(16, 32, &left_only);
        assert!((sig.vector[16] / WEIGHT_CENTROID - 0.25).abs() < 1e-4);
        assert!((sig.vector[17] / WEIGHT_CENTROID - 0.5).abs() < 1e-4);
    }

    #[test]
    fn hog_suppresses_faint_noise_in_flat_tiles() {
        let ext = FeatureExtractor::new(8, 16);
        let mut noisy_flat = vec![100u8; 16 * 32];
        noisy_flat[10 * 16 + 8] = 102;

        let sig = ext.extract_signature(16, 32, &noisy_flat);
        let hog_sum: f32 = sig.vector[8..16].iter().sum::<f32>() / WEIGHT_HOG;
        assert!(
            hog_sum < 0.05,
            "Expected flat noisy tile HOG sum < 0.05, got {}",
            hog_sum
        );
    }

    #[test]
    fn sharpness_distinguishes_dot_from_flat() {
        let ext = FeatureExtractor::new(8, 16);
        let flat = ext.extract_signature(16, 32, &vec![128u8; 16 * 32]);

        let mut dot = vec![0u8; 16 * 32];
        for y in 14..18 {
            for x in 6..10 {
                dot[y * 16 + x] = 255;
            }
        }
        let dot_sig = ext.extract_signature(16, 32, &dot);
        assert!(dot_sig.vector[18] > flat.vector[18] + 0.05);
    }

    #[test]
    fn raster_rmse_distinguishes_opposite_diagonals() {
        let ext = FeatureExtractor::new(8, 16);
        let mut slash = vec![0u8; 16 * 32];
        let mut backslash = vec![0u8; 16 * 32];
        for y in 0..32 {
            let x_bs = y / 2;
            let x_sl = 15 - x_bs;
            slash[y * 16 + x_sl] = 255;
            backslash[y * 16 + x_bs] = 255;
        }
        let s1 = ext.extract_signature(16, 32, &slash);
        let s2 = ext.extract_signature(16, 32, &backslash);
        assert!(FeatureExtractor::raster_rmse(&s1.raster_8x8, &s1.raster_8x8) < 1e-6);
        assert!(FeatureExtractor::raster_rmse(&s1.raster_8x8, &s2.raster_8x8) > 0.08);
    }
}
