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

/// Precomputed 1D horizontal prefix-sum sample points dividing `[0, src_w]` into 8 equal bins.
#[derive(Clone, Copy)]
pub(crate) struct BandHorizPlan {
    pub src_w: u32,
    pub idx: [u16; 9],
    pub frac: [f32; 9],
    pub inv_sub_w: f32,
}

impl BandHorizPlan {
    pub fn new(src_w: u32) -> Self {
        let mut plan = Self {
            src_w,
            idx: [0; 9],
            frac: [0.0; 9],
            inv_sub_w: if src_w > 0 { 8.0 / src_w as f32 } else { 0.0 },
        };
        if src_w == 0 {
            return plan;
        }
        let w_f = src_w as f32;
        for k in 0..8 {
            let fx = (k as f32 * w_f) * 0.125;
            let i = (fx.floor() as u32).min(src_w - 1);
            plan.idx[k] = i as u16;
            plan.frac[k] = fx - i as f32;
        }
        plan.idx[8] = src_w as u16;
        plan.frac[8] = 0.0;
        plan
    }
}

/// Prefix-sum integral representation of a single proportional row strip (`row_w × cell_h`),
/// enabling O(1) feature & 8x8 raster extraction for any horizontal sub-span `[x0, x0 + w]`.
pub(crate) struct RowIntegralStrip {
    row_w: usize,
    cell_h: usize,
    ps_band: [Vec<f32>; 8],
    ps_hog: Vec<[f32; 8]>,
    ps_hog_total: Vec<f32>,
    ps_lap: Vec<f32>,
}

impl RowIntegralStrip {
    pub fn from_luma_row(
        buf: &[u8],
        stride: usize,
        row_y0: usize,
        row_w: usize,
        cell_h: u32,
    ) -> Self {
        let ch = cell_h as usize;
        let mut ps_band: [Vec<f32>; 8] = std::array::from_fn(|_| vec![0.0f32; row_w + 1]);
        let mut ps_hog = vec![[0.0f32; 8]; row_w + 1];
        let mut ps_hog_total = vec![0.0f32; row_w + 1];
        let mut ps_lap = vec![0.0f32; row_w + 1];

        if row_w == 0 || ch == 0 || stride == 0 {
            return Self {
                row_w,
                cell_h: ch,
                ps_band,
                ps_hog,
                ps_hog_total,
                ps_lap,
            };
        }

        const INV_255: f32 = 1.0 / 255.0;

        // 1. Convert the row strip once to contiguous f32 [0.0, 1.0]
        let mut strip = vec![0.0f32; ch * row_w];
        for y in 0..ch {
            let src = &buf[(row_y0 + y) * stride..(row_y0 + y) * stride + row_w];
            let dst = &mut strip[y * row_w..(y + 1) * row_w];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s as f32 * INV_255;
            }
        }

        // 2. Build 8 vertical-band prefix sums along x via exact continuous band overlap
        let band_h = ch as f32 * 0.125;
        let inv_band_h = 1.0 / band_h;
        for (ry, ps) in ps_band.iter_mut().enumerate() {
            let y_a = ry as f32 * band_h;
            let y_b = (ry + 1) as f32 * band_h;
            let y_start = (y_a.floor() as usize).min(ch - 1);
            let y_end = (y_b.ceil() as usize).min(ch);

            for y in y_start..y_end {
                let ov = (y_b.min((y + 1) as f32) - y_a.max(y as f32)).max(0.0);
                if ov <= 0.0 {
                    continue;
                }
                let w = ov * inv_band_h;
                let row = &strip[y * row_w..(y + 1) * row_w];
                for x in 0..row_w {
                    ps[x + 1] += row[x] * w;
                }
            }
            // Convert per-column sums into inclusive prefix sums
            let mut acc = 0.0f32;
            for slot in ps.iter_mut().skip(1) {
                acc += *slot;
                *slot = acc;
            }
        }

        // 3. Compute Sobel HOG & Laplacian energy ONCE across interior rows (1..ch-1)
        if ch >= 3 && row_w >= 3 {
            let mut col_hog = vec![[0.0f32; 8]; row_w];
            let mut col_hog_tot = vec![0.0f32; row_w];
            let mut col_lap = vec![0.0f32; row_w];

            for y in 1..(ch - 1) {
                let up = (y - 1) * row_w;
                let mid = y * row_w;
                let dn = (y + 1) * row_w;

                for x in 1..(row_w - 1) {
                    let tl = strip[up + x - 1];
                    let t = strip[up + x];
                    let tr = strip[up + x + 1];
                    let l = strip[mid + x - 1];
                    let c = strip[mid + x];
                    let r = strip[mid + x + 1];
                    let bl = strip[dn + x - 1];
                    let b = strip[dn + x];
                    let br = strip[dn + x + 1];

                    let lap = 4.0 * c - t - b - l - r;
                    col_lap[x] += lap * lap;

                    let gx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
                    let gy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
                    let mag_sq = gx * gx + gy * gy;
                    if mag_sq > 0.0001 {
                        let mag = mag_sq.sqrt();
                        let bin = hog_orientation_bin(gx, gy);
                        col_hog[x][bin] += mag;
                        col_hog_tot[x] += mag;
                    }
                }
            }

            let mut acc_hog = [0.0f32; 8];
            let mut acc_tot = 0.0f32;
            let mut acc_lap = 0.0f32;
            for x in 0..row_w {
                for b in 0..8 {
                    acc_hog[b] += col_hog[x][b];
                }
                acc_tot += col_hog_tot[x];
                acc_lap += col_lap[x];
                ps_hog[x + 1] = acc_hog;
                ps_hog_total[x + 1] = acc_tot;
                ps_lap[x + 1] = acc_lap;
            }
        }

        Self {
            row_w,
            cell_h: ch,
            ps_band,
            ps_hog,
            ps_hog_total,
            ps_lap,
        }
    }

    /// Extracts a 20D signature + 8x8 PSF-blurred raster for `[x0, x0 + plan.src_w]` in O(1).
    #[inline]
    pub fn extract_patch(&self, x0: usize, plan: &BandHorizPlan, luma_bias: f32) -> FeatureSignature {
        let actual_w = plan.src_w as usize;
        if actual_w == 0 || x0 + actual_w > self.row_w || self.cell_h == 0 {
            return empty_signature();
        }

        let mut sig = [0.0f32; 20];
        let mut raw_8x8 = [0.0f32; 64];
        let has_bias = luma_bias.abs() > 1e-6;
        let inv_sub_w = plan.inv_sub_w;

        let mut total_mass = 0.0f32;
        let mut sum_x = 0.0f32;
        let mut sum_y = 0.0f32;

        // 1. O(1) 8x8 band integrals + centroid + density
        for (ry, ps) in self.ps_band.iter().enumerate() {
            let mut p = [0.0f32; 9];
            for k in 0..8 {
                let idx = x0 + plan.idx[k] as usize;
                let frac = plan.frac[k];
                p[k] = if frac == 0.0 {
                    ps[idx]
                } else {
                    ps[idx] + (ps[idx + 1] - ps[idx]) * frac
                };
            }
            p[8] = ps[x0 + actual_w];

            let fy = ry as f32 + 0.5;
            let mut row_mass = 0.0f32;
            let base = ry * 8;
            for rx in 0..8 {
                let mut v = (p[rx + 1] - p[rx]) * inv_sub_w;
                if has_bias {
                    v = (v + luma_bias).clamp(0.0, 1.0);
                } else {
                    v = v.clamp(0.0, 1.0);
                }
                raw_8x8[base + rx] = v;
                row_mass += v;
                sum_x += (rx as f32 + 0.5) * v;
            }
            total_mass += row_mass;
            sum_y += fy * row_mass;
        }

        // 2. 2x4 Spatial Intensity Grid (Dims 0-7)
        for gy in 0..4 {
            let r0 = (gy * 2) * 8;
            let r1 = r0 + 8;
            let left_sum = raw_8x8[r0]
                + raw_8x8[r0 + 1]
                + raw_8x8[r0 + 2]
                + raw_8x8[r0 + 3]
                + raw_8x8[r1]
                + raw_8x8[r1 + 1]
                + raw_8x8[r1 + 2]
                + raw_8x8[r1 + 3];
            let right_sum = raw_8x8[r0 + 4]
                + raw_8x8[r0 + 5]
                + raw_8x8[r0 + 6]
                + raw_8x8[r0 + 7]
                + raw_8x8[r1 + 4]
                + raw_8x8[r1 + 5]
                + raw_8x8[r1 + 6]
                + raw_8x8[r1 + 7];
            sig[gy * 2] = (left_sum * 0.125) * WEIGHT_SPATIAL;
            sig[gy * 2 + 1] = (right_sum * 0.125) * WEIGHT_SPATIAL;
        }

        // 3. Centroid X & Y (Dims 16-17) and Raw Density (Dim 19)
        let (cx, cy) = if total_mass > 1e-4 {
            let inv_8m = 1.0 / (8.0 * total_mass);
            ((sum_x * inv_8m).clamp(0.0, 1.0), (sum_y * inv_8m).clamp(0.0, 1.0))
        } else {
            (0.5, 0.5)
        };
        sig[16] = cx * WEIGHT_CENTROID;
        sig[17] = cy * WEIGHT_CENTROID;

        let raw_density = total_mass * (1.0 / 64.0);
        sig[19] = raw_density * WEIGHT_DENSITY;

        // 4. O(1) 8-Directional HOG (Dims 8-15) & RMS Laplacian Sharpness (Dim 18)
        let (ix0, ix1) = if actual_w >= 3 {
            (x0 + 1, x0 + actual_w - 1)
        } else {
            (x0, x0 + actual_w)
        };
        let interior_w = (ix1 - ix0).max(1);
        let interior_h = self.cell_h.saturating_sub(2).max(1);
        let interior_pixels = (interior_w * interior_h) as f32;

        let total_mag = (self.ps_hog_total[ix1] - self.ps_hog_total[ix0]).max(0.0);
        let hog_denom = total_mag + 0.02 * interior_pixels;
        let h0 = &self.ps_hog[ix0];
        let h1 = &self.ps_hog[ix1];
        for i in 0..8 {
            sig[8 + i] = ((h1[i] - h0[i]).max(0.0) / hog_denom) * WEIGHT_HOG;
        }

        let lap_energy = (self.ps_lap[ix1] - self.ps_lap[ix0]).max(0.0);
        let rms_lap = (lap_energy / interior_pixels).sqrt();
        // Native-resolution Laplacian is slightly crisper than upsampled 16x32; 0.75 aligns scales
        let norm_sharpness = ((rms_lap * 0.75) / 2.0).clamp(0.0, 1.0);
        sig[18] = norm_sharpness * WEIGHT_SHARPNESS;

        let raster_8x8 = psf_blur_8x8(&raw_8x8);

        FeatureSignature {
            vector: sig,
            raster_8x8,
            raw_density,
        }
    }
}

/// Precomputed 1D horizontal resampling weights for mapping `src_w` pixels to `gw` columns.
#[derive(Clone, Copy)]
struct HorizResamplePlan {
    x0: [u16; 24],
    x1: [u16; 24],
    wx: [f32; 24],
}

impl HorizResamplePlan {
    fn new(src_w: u32, gw: u32) -> Self {
        let gw_usize = gw as usize;
        let mut plan = Self {
            x0: [0; 24],
            x1: [0; 24],
            wx: [0.0; 24],
        };
        if src_w == 0 || gw == 0 {
            return plan;
        }
        let scale_x = src_w as f32 / gw as f32;
        let max_sx = src_w - 1;
        for x in 0..gw_usize {
            let fx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, max_sx as f32);
            let i0 = fx.floor() as u32;
            let i1 = (i0 + 1).min(max_sx);
            plan.x0[x] = i0 as u16;
            plan.x1[x] = i1 as u16;
            plan.wx[x] = fx - i0 as f32;
        }
        plan
    }
}

/// Exact branch-based 8-directional HOG bin lookup in `[0°, 180°)` (22.5° per bin),
/// avoiding costly `atan2` and `to_degrees` calls.
#[inline(always)]
fn hog_orientation_bin(gx: f32, gy: f32) -> usize {
    // Fold into upper half-plane [0°, 180°) so gy >= 0.
    let (fx, fy) = if gy < 0.0 { (-gx, -gy) } else { (gx, gy) };
    // tan(22.5°) = sqrt(2) - 1, tan(67.5°) = sqrt(2) + 1
    const TAN_22_5: f32 = 0.414_213_57;
    const TAN_67_5: f32 = 2.414_213_5;

    if fx >= 0.0 {
        if fy < fx * TAN_22_5 {
            0
        } else if fy < fx {
            1
        } else if fy < fx * TAN_67_5 {
            2
        } else {
            3
        }
    } else {
        let ax = -fx;
        if fy > ax * TAN_67_5 {
            4
        } else if fy > ax {
            5
        } else if fy > ax * TAN_22_5 {
            6
        } else {
            7
        }
    }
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
        self.extract_from_strided(data, width as usize, 0, 0, width, height, 0.0)
    }

    /// Extracts a signature directly from a rectangular sub-region `(x0, y0, width, height)`
    /// of a larger grayscale buffer (`stride` bytes per row) with zero intermediate copies.
    #[allow(clippy::too_many_arguments)]
    pub fn extract_from_strided(
        &self,
        buf_u8: &[u8],
        stride: usize,
        x0: usize,
        y0: usize,
        src_w: u32,
        src_h: u32,
        luma_bias: f32,
    ) -> FeatureSignature {
        if src_w == 0 || src_h == 0 || stride == 0 {
            return empty_signature();
        }
        let (gw, gh) = self.grid_size;
        let gw_usize = gw as usize;
        let gh_usize = gh as usize;
        let mut buf = [0.0f32; 1024];
        const INV_255: f32 = 1.0 / 255.0;
        let has_bias = luma_bias.abs() > 1e-6;

        if src_w == gw && src_h == gh {
            for y in 0..gh_usize {
                let src_off = (y0 + y) * stride + x0;
                let dst_off = y * gw_usize;
                if has_bias {
                    for x in 0..gw_usize {
                        buf[dst_off + x] =
                            (buf_u8[src_off + x] as f32 * INV_255 + luma_bias).clamp(0.0, 1.0);
                    }
                } else {
                    for x in 0..gw_usize {
                        buf[dst_off + x] = buf_u8[src_off + x] as f32 * INV_255;
                    }
                }
            }
        } else {
            let plan = HorizResamplePlan::new(src_w, gw);
            let scale_y = src_h as f32 / gh as f32;
            let max_sy = src_h - 1;

            for y in 0..gh_usize {
                let fy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_sy as f32);
                let sy0 = fy.floor() as usize;
                let sy1 = (sy0 + 1).min(max_sy as usize);
                let wy = fy - sy0 as f32;
                let inv_wy = 1.0 - wy;

                let r0_off = (y0 + sy0) * stride + x0;
                let r1_off = (y0 + sy1) * stride + x0;
                let dst_off = y * gw_usize;

                if has_bias {
                    for x in 0..gw_usize {
                        let ix0 = plan.x0[x] as usize;
                        let ix1 = plan.x1[x] as usize;
                        let wx = plan.wx[x];
                        let inv_wx = 1.0 - wx;
                        let v00 = (buf_u8[r0_off + ix0] as f32 * INV_255 + luma_bias).clamp(0.0, 1.0);
                        let v10 = (buf_u8[r0_off + ix1] as f32 * INV_255 + luma_bias).clamp(0.0, 1.0);
                        let v01 = (buf_u8[r1_off + ix0] as f32 * INV_255 + luma_bias).clamp(0.0, 1.0);
                        let v11 = (buf_u8[r1_off + ix1] as f32 * INV_255 + luma_bias).clamp(0.0, 1.0);
                        let top = v00 * inv_wx + v10 * wx;
                        let bot = v01 * inv_wx + v11 * wx;
                        buf[dst_off + x] = top * inv_wy + bot * wy;
                    }
                } else {
                    for x in 0..gw_usize {
                        let ix0 = plan.x0[x] as usize;
                        let ix1 = plan.x1[x] as usize;
                        let wx = plan.wx[x];
                        let inv_wx = 1.0 - wx;
                        let v00 = buf_u8[r0_off + ix0] as f32;
                        let v10 = buf_u8[r0_off + ix1] as f32;
                        let v01 = buf_u8[r1_off + ix0] as f32;
                        let v11 = buf_u8[r1_off + ix1] as f32;
                        let top = v00 * inv_wx + v10 * wx;
                        let bot = v01 * inv_wx + v11 * wx;
                        buf[dst_off + x] = (top * inv_wy + bot * wy) * INV_255;
                    }
                }
            }
        }

        extract_from_canonical_buf(&buf, gw_usize, gh_usize)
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

/// Computes the full 20D structural signature and 8x8 PSF-blurred raster from a canonical
/// `gw × gh` buffer in two fused cache-hot passes (zero heap allocations, zero trig calls).
fn extract_from_canonical_buf(buf: &[f32; 1024], gw_usize: usize, gh_usize: usize) -> FeatureSignature {
    let mut sig = [0.0f32; 20];

    // --- Fused Pass 1: 8x8 raster sums, 2x4 spatial grid (derived from 8x8), centroid, density ---
    let mut raw_8x8 = [0.0f32; 64];
    let step_x = gw_usize / 8;
    let step_y = gh_usize / 8;
    let inv_cell_area = 1.0 / (step_x * step_y) as f32;

    let mut total_mass = 0.0f32;
    let mut sum_x = 0.0f32;
    let mut sum_y = 0.0f32;

    for ry in 0..8 {
        let y_start = ry * step_y;
        let y_end = y_start + step_y;
        for rx in 0..8 {
            let x_start = rx * step_x;
            let x_end = x_start + step_x;
            let mut s = 0.0f32;
            for y in y_start..y_end {
                let row_off = y * gw_usize;
                let fy = y as f32 + 0.5;
                let mut row_s = 0.0f32;
                for x in x_start..x_end {
                    let val = buf[row_off + x];
                    row_s += val;
                    sum_x += (x as f32 + 0.5) * val;
                }
                s += row_s;
                sum_y += fy * row_s;
            }
            total_mass += s;
            raw_8x8[ry * 8 + rx] = s * inv_cell_area;
        }
    }

    // 2x4 Spatial Intensity Grid (Dims 0-7): each block is an exact 4x2 group of 8x8 cells!
    for gy in 0..4 {
        let r0 = (gy * 2) * 8;
        let r1 = r0 + 8;
        let left_sum = raw_8x8[r0]
            + raw_8x8[r0 + 1]
            + raw_8x8[r0 + 2]
            + raw_8x8[r0 + 3]
            + raw_8x8[r1]
            + raw_8x8[r1 + 1]
            + raw_8x8[r1 + 2]
            + raw_8x8[r1 + 3];
        let right_sum = raw_8x8[r0 + 4]
            + raw_8x8[r0 + 5]
            + raw_8x8[r0 + 6]
            + raw_8x8[r0 + 7]
            + raw_8x8[r1 + 4]
            + raw_8x8[r1 + 5]
            + raw_8x8[r1 + 6]
            + raw_8x8[r1 + 7];
        sig[gy * 2] = (left_sum * 0.125) * WEIGHT_SPATIAL;
        sig[gy * 2 + 1] = (right_sum * 0.125) * WEIGHT_SPATIAL;
    }

    // Centroid X & Y (Dims 16-17)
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

    // Global Average Brightness / Stroke Density (Dim 19)
    let raw_density = total_mass / (gw_usize * gh_usize) as f32;
    sig[19] = raw_density * WEIGHT_DENSITY;

    // --- Fused Pass 2: 8-Directional HOG (Dims 8-15) + RMS Laplacian Sharpness (Dim 18) ---
    let mut hog_bins = [0.0f32; 8];
    let mut total_magnitude = 0.0f32;
    let mut lap_energy = 0.0f32;
    let interior_pixels = ((gw_usize - 2) * (gh_usize - 2)) as f32;

    for y in 1..(gh_usize - 1) {
        let up = (y - 1) * gw_usize;
        let mid = y * gw_usize;
        let dn = (y + 1) * gw_usize;

        for x in 1..(gw_usize - 1) {
            let tl = buf[up + x - 1];
            let t = buf[up + x];
            let tr = buf[up + x + 1];
            let l = buf[mid + x - 1];
            let c = buf[mid + x];
            let r = buf[mid + x + 1];
            let bl = buf[dn + x - 1];
            let b = buf[dn + x];
            let br = buf[dn + x + 1];

            let lap = 4.0 * c - t - b - l - r;
            lap_energy += lap * lap;

            let gx = (tr + 2.0 * r + br) - (tl + 2.0 * l + bl);
            let gy = (bl + 2.0 * b + br) - (tl + 2.0 * t + tr);
            let mag_sq = gx * gx + gy * gy;
            if mag_sq > 0.0001 {
                let mag = mag_sq.sqrt();
                let bin = hog_orientation_bin(gx, gy);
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

    let rms_lap = (lap_energy / interior_pixels).sqrt();
    let norm_sharpness = (rms_lap / 2.0).clamp(0.0, 1.0);
    sig[18] = norm_sharpness * WEIGHT_SHARPNESS;

    let raster_8x8 = psf_blur_8x8(&raw_8x8);

    FeatureSignature {
        vector: sig,
        raster_8x8,
        raw_density,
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
