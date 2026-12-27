use crate::features::{BandHorizPlan, FeatureExtractor, FeatureSignature, RowIntegralStrip};
use crate::font::RasterizedGlyph;
use crate::shaping::ShapingRules;
use image::GrayImage;
use kdtree::distance::squared_euclidean;
use kdtree::KdTree;
use rand::prelude::*;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Weight blending Stage-1 20D structural distance (scaled by 1/3) and Stage-2 8x8 PSF raster RMSE.
const STAGE1_FEATURE_WEIGHT: f32 = 0.45;
const STAGE2_RASTER_WEIGHT: f32 = 0.55;
const FEATURE_DIST_NORM: f32 = 3.0;

#[derive(Debug, Clone)]
pub struct CharacterFeature {
    pub character: char,
    pub raw_density: f32,
    pub normalized_density: f32,
    /// Normalized 20D structural vector matching the KD-Tree point.
    pub vector: [f32; 20],
    /// Normalized 8x8 PSF-blurred raster template in `[0.0, 1.0]` for Stage-2 re-ranking.
    pub raster_8x8: [f32; 64],
}

/// Summary metrics produced when a monospaced glyph library is validated, self-healed, and indexed.
#[derive(Debug, Clone)]
pub struct LibraryInfo {
    pub loaded_count: usize,
    pub cell_width: u32,
    pub cell_height: u32,
    /// Exact floating-point mean advance width of the aligned monospace glyphs.
    pub advance_width: f32,
    /// Exact floating-point line height in pixels (defaults to `cell_height as f32` unless set).
    pub exact_cell_height: f32,
    pub dominant_ratio: f32,
    pub discarded_count: usize,
    pub min_density: f32,
    pub max_density: f32,
    pub warning: Option<String>,
}

pub struct CharacterMatcher {
    /// In-memory library mapping numerical indices to characters, densities, and raster templates
    pub library: Vec<CharacterFeature>,
    /// High-performance KD-Tree spatial index for Stage-1 20-dimensional coarse recall
    pub tree: KdTree<f32, usize, [f32; 20]>,
    pub extractor: FeatureExtractor,
    pub cell_width: u32,
    pub cell_height: u32,
    /// Exact floating-point advance width of the loaded monospace glyph library.
    pub advance_width: f32,
    /// Exact floating-point line height in pixels for aspect-ratio and row-count calculations.
    pub exact_cell_height: f32,
    pub min_density: f32,
    pub max_density: f32,
}

impl CharacterMatcher {
    pub fn new(target_size: (u32, u32)) -> Self {
        Self {
            library: Vec::new(),
            tree: KdTree::new(20),
            extractor: FeatureExtractor::new(target_size.0, target_size.1),
            cell_width: target_size.0,
            cell_height: target_size.1,
            advance_width: target_size.0 as f32,
            exact_cell_height: target_size.1 as f32,
            min_density: 0.0,
            max_density: 1.0,
        }
    }

    /// Records the exact unrounded line height in pixels for accurate mono aspect calculation.
    pub fn set_exact_cell_height(&mut self, exact_height: f32) {
        if exact_height.is_finite() && exact_height > 0.0 {
            self.exact_cell_height = exact_height;
        }
    }

    /// Loads glyph database, applies whitelist/blacklist filters, performs autonomic
    /// monospace self-healing / proportional font blocking, normalizes glyph density
    /// domain to `[0, 1]`, and indexes all aligned glyphs in the 20D KD-Tree.
    pub fn load_library(
        &mut self,
        glyphs: Vec<RasterizedGlyph>,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
    ) -> Result<LibraryInfo, String> {
        self.library.clear();
        self.tree = KdTree::new(20);

        let whitelist_set: Option<HashSet<char>> = whitelist.map(|s| s.chars().collect());
        let blacklist_set: Option<HashSet<char>> = blacklist.map(|s| s.chars().collect());

        let mut filtered_glyphs = Vec::with_capacity(glyphs.len());
        for glyph in glyphs {
            if glyph.width == 0 || glyph.height == 0 {
                continue;
            }
            if let Some(ref ws) = whitelist_set {
                if !ws.contains(&glyph.character) {
                    continue;
                }
            }
            if let Some(ref bs) = blacklist_set {
                if bs.contains(&glyph.character) {
                    continue;
                }
            }
            filtered_glyphs.push(glyph);
        }

        if filtered_glyphs.is_empty() {
            return Err("no valid characters left after filtering".to_string());
        }

        let mut width_counts: HashMap<usize, usize> = HashMap::new();
        for glyph in &filtered_glyphs {
            *width_counts.entry(glyph.width).or_insert(0) += 1;
        }

        let (&dominant_width, &max_count) = width_counts
            .iter()
            .max_by_key(|&(&w, &count)| (count, w))
            .ok_or_else(|| "failed to determine dominant glyph width".to_string())?;

        let total_count = filtered_glyphs.len();
        let dominant_ratio = max_count as f32 / total_count as f32;
        let discarded_count = total_count - max_count;

        let warning = if max_count == total_count {
            None
        } else if dominant_ratio >= 0.70 {
            Some(format!(
                "non-strict monospace font: dominant width {}px ({:.1}%), discarded {} mismatched glyphs",
                dominant_width,
                dominant_ratio * 100.0,
                discarded_count
            ))
        } else {
            let mut sorted_dist: Vec<(usize, usize)> = width_counts.into_iter().collect();
            sorted_dist.sort_by_key(|&(w, _)| w);
            let mut distribution_info = String::new();
            for (i, (w, c)) in sorted_dist.into_iter().enumerate() {
                if i > 0 {
                    distribution_info.push_str(", ");
                }
                distribution_info.push_str(&format!("{}px:{}", w, c));
            }
            return Err(format!(
                "proportional font rejected in mono layout (dominant width {}px = {:.1}%; distribution: {}); use a monospace font, narrow the charset, or pass --layout proportional",
                dominant_width,
                dominant_ratio * 100.0,
                distribution_info
            ));
        };

        let aligned_glyphs: Vec<RasterizedGlyph> = filtered_glyphs
            .into_iter()
            .filter(|g| g.width == dominant_width)
            .collect();

        let cell_width = dominant_width as u32;
        let cell_height = aligned_glyphs
            .first()
            .map(|g| g.height as u32)
            .unwrap_or(1)
            .max(1);

        let (adv_sum, adv_count) = aligned_glyphs
            .iter()
            .filter(|g| g.advance_width.is_finite() && g.advance_width > 0.0)
            .fold((0.0f64, 0usize), |(s, c), g| {
                (s + g.advance_width as f64, c + 1)
            });
        let advance_width = if adv_count > 0 {
            (adv_sum / adv_count as f64) as f32
        } else {
            cell_width as f32
        };
        let exact_cell_height = cell_height as f32;

        self.cell_width = cell_width;
        self.cell_height = cell_height;
        self.advance_width = advance_width;
        self.exact_cell_height = exact_cell_height;
        self.extractor = FeatureExtractor::new(cell_width, cell_height);

        // Pass 1: Extract raw signatures (parallelized when `parallel` feature is enabled)
        let extractor = &self.extractor;
        #[cfg(feature = "parallel")]
        let extracted: Vec<(char, FeatureSignature)> = aligned_glyphs
            .par_iter()
            .map(|glyph| {
                let sig = extractor.extract_signature(
                    glyph.width as u32,
                    glyph.height as u32,
                    &glyph.bitmap,
                );
                (glyph.character, sig)
            })
            .collect();

        #[cfg(not(feature = "parallel"))]
        let extracted: Vec<(char, FeatureSignature)> = aligned_glyphs
            .iter()
            .map(|glyph| {
                let sig = extractor.extract_signature(
                    glyph.width as u32,
                    glyph.height as u32,
                    &glyph.bitmap,
                );
                (glyph.character, sig)
            })
            .collect();

        let mut min_density = f32::INFINITY;
        let mut max_density = 0.0f32;
        for (_, sig) in &extracted {
            min_density = min_density.min(sig.raw_density);
            max_density = max_density.max(sig.raw_density);
        }

        if !min_density.is_finite() {
            min_density = 0.0;
        }
        self.min_density = min_density;
        self.max_density = max_density;

        // Pass 2: Normalize spatial/density features & 8x8 raster templates, then build KD-Tree
        for (character, mut sig) in extracted {
            FeatureExtractor::normalize_glyph_signature(&mut sig, max_density);
            let normalized_density = if max_density > 1e-4 {
                (sig.raw_density / max_density).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let idx = self.library.len();
            self.library.push(CharacterFeature {
                character,
                raw_density: sig.raw_density,
                normalized_density,
                vector: sig.vector,
                raster_8x8: sig.raster_8x8,
            });

            self.tree.add(sig.vector, idx).map_err(|e| {
                format!("failed to insert glyph '{}' into kd-tree: {:?}", character, e)
            })?;
        }

        Ok(LibraryInfo {
            loaded_count: self.library.len(),
            cell_width,
            cell_height,
            advance_width,
            exact_cell_height,
            dominant_ratio,
            discarded_count,
            min_density,
            max_density,
            warning,
        })
    }

    /// Two-Stage matching: Stage-1 20D KD-Tree coarse recall followed by Stage-2 8x8 PSF
    /// raster RMSE re-ranking, optional neighbor repetition penalty, and Top-K temperature sampling.
    pub fn find_match_refined<R: Rng>(
        &self,
        target: &FeatureSignature,
        top_k: usize,
        temp: f32,
        avoid_neighbors: &[char],
        repeat_penalty: f32,
        rng: &mut R,
    ) -> Option<&CharacterFeature> {
        if self.library.is_empty() {
            return None;
        }

        let point = sanitize_point(&target.vector);
        let recall_k = (top_k.max(4) + 16).min(self.library.len());
        let mut recalled_buf: Vec<(f32, usize)> = Vec::with_capacity(recall_k);
        if self.library.len() <= 128 {
            for (idx, item) in self.library.iter().enumerate() {
                recalled_buf.push((sq_dist_20(&point, &item.vector), idx));
            }
            if recalled_buf.len() > recall_k {
                recalled_buf.select_nth_unstable_by(recall_k, |a, b| a.0.total_cmp(&b.0));
                recalled_buf.truncate(recall_k);
            }
        } else {
            let recalled = match self.tree.nearest(&point, recall_k, &squared_euclidean) {
                Ok(res) if !res.is_empty() => res,
                _ => return self.library.first(),
            };
            for &(sq_dist, &idx) in &recalled {
                recalled_buf.push((sq_dist, idx));
            }
        }

        let mut scored: Vec<(f32, usize)> = Vec::with_capacity(recalled_buf.len());
        for &(sq_dist, idx) in &recalled_buf {
            let item = &self.library[idx];
            let feat_dist = sq_dist.max(0.0).sqrt() / FEATURE_DIST_NORM;
            let ras_dist = FeatureExtractor::raster_rmse(&target.raster_8x8, &item.raster_8x8);
            let rep = if repeat_penalty > 0.0
                && item.character != ' '
                && item.character != '\u{3000}'
                && avoid_neighbors.contains(&item.character)
            {
                repeat_penalty
            } else {
                0.0
            };
            let combined = STAGE1_FEATURE_WEIGHT * feat_dist + STAGE2_RASTER_WEIGHT * ras_dist + rep;
            scored.push((combined, idx));
        }

        scored.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| self.library[a.1].character.cmp(&self.library[b.1].character))
        });

        let final_k = top_k.max(1).min(scored.len());
        let chosen_idx = if !temp.is_finite() || temp < 0.01 || final_k <= 1 {
            scored[0].1
        } else {
            sample_softmax(&scored[..final_k], temp * 0.35, rng)
        };

        Some(&self.library[chosen_idx])
    }

    /// Legacy 20D-only query helper preserved for compatibility.
    pub fn find_match_with_policy(
        &self,
        target_signature: &[f32; 20],
        top_k: usize,
        temp: f32,
    ) -> (char, f32) {
        let mut rng = rand::thread_rng();
        self.find_match_with_rng(target_signature, top_k, temp, &mut rng)
    }

    /// Legacy 20D-only query helper with explicit RNG.
    pub fn find_match_with_rng<R: Rng>(
        &self,
        target_signature: &[f32; 20],
        top_k: usize,
        temp: f32,
        rng: &mut R,
    ) -> (char, f32) {
        if self.library.is_empty() {
            return (' ', 0.0);
        }

        let point = sanitize_point(target_signature);
        let actual_k = top_k.max(1).min(self.library.len());
        let results = match self.tree.nearest(&point, actual_k, &squared_euclidean) {
            Ok(res) if !res.is_empty() => res,
            _ => {
                let item = &self.library[0];
                return (item.character, item.normalized_density);
            }
        };

        if !temp.is_finite() || temp < 0.01 || results.len() <= 1 {
            let (_, &best_idx) = results[0];
            let item = &self.library[best_idx];
            return (item.character, item.normalized_density);
        }

        let mut candidates = Vec::with_capacity(results.len());
        for &(sq_dist, &idx) in &results {
            candidates.push((sq_dist.max(0.0).sqrt(), idx));
        }

        let chosen = sample_softmax(&candidates, temp, rng);
        let item = &self.library[chosen];
        (item.character, item.normalized_density)
    }
}

/// Glyph metadata stored inside a proportional width bucket.
#[derive(Debug, Clone)]
pub struct ProportionalGlyph {
    pub character: char,
    pub advance_width: f32,
    pub raw_density: f32,
    pub normalized_density: f32,
    pub vector: [f32; 20],
    pub raster_8x8: [f32; 64],
}

/// A quantized width bucket holding its own aspect-adapted `FeatureExtractor` and 20D KD-Tree.
pub struct WidthBucket {
    pub bucket_width: u32,
    pub representative_advance: f32,
    pub extractor: FeatureExtractor,
    pub glyphs: Vec<ProportionalGlyph>,
    pub tree: KdTree<f32, usize, [f32; 20]>,
}

/// Summary metrics produced when a proportional glyph library is indexed across width buckets.
#[derive(Debug, Clone)]
pub struct ProportionalLibraryInfo {
    pub loaded_count: usize,
    pub bucket_count: usize,
    pub cell_height: u32,
    /// Exact floating-point line height in pixels (defaults to `cell_height as f32` unless set).
    pub exact_cell_height: f32,
    pub avg_advance_width: f32,
    pub min_advance_width: f32,
    pub max_advance_width: f32,
    pub min_density: f32,
    pub max_density: f32,
    pub kerning_pairs: usize,
    pub ligature_rules: usize,
}

/// Result of matching one horizontal step along a proportional text row.
#[derive(Debug, Clone, Copy)]
pub struct ProportionalMatch {
    pub character: char,
    pub normalized_density: f32,
    pub actual_advance: f32,
    pub kern_px: f32,
    pub used_kern_fallback: bool,
}

/// A placed glyph along a solved proportional row, including its exact `[start_x, end_x]` span.
#[derive(Debug, Clone, Copy)]
pub struct ProportionalStep {
    pub character: char,
    pub normalized_density: f32,
    pub start_x: f32,
    pub actual_advance: f32,
    pub kern_px: f32,
    pub used_kern_fallback: bool,
}

/// Width-bucketed spatial matcher for proportional fonts with Two-Stage raster re-ranking,
/// area-weighted 1D DP row optimization, and OpenType kerning/ligature avoidance.
pub struct ProportionalMatcher {
    pub buckets: Vec<WidthBucket>,
    pub cell_height: u32,
    /// Exact floating-point line height in pixels for accurate row-count calculation.
    pub exact_cell_height: f32,
    pub avg_advance_width: f32,
    pub min_advance_width: f32,
    pub max_advance_width: f32,
    pub min_density: f32,
    pub max_density: f32,
    pub shaping: ShapingRules,
}

impl Default for ProportionalMatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl ProportionalMatcher {
    pub fn new() -> Self {
        Self {
            buckets: Vec::new(),
            cell_height: 16,
            exact_cell_height: 16.0,
            avg_advance_width: 8.0,
            min_advance_width: 4.0,
            max_advance_width: 16.0,
            min_density: 0.0,
            max_density: 1.0,
            shaping: ShapingRules::default(),
        }
    }

    /// Records the exact unrounded line height in pixels for accurate proportional row counts.
    pub fn set_exact_cell_height(&mut self, exact_height: f32) {
        if exact_height.is_finite() && exact_height > 0.0 {
            self.exact_cell_height = exact_height;
        }
    }

    /// Builds width-bucketed KD-Trees for arbitrary proportional fonts and extracts OpenType
    /// `GPOS`/`kern` kerning pairs and `GSUB` ligature rules from face `0` of `font_data`.
    pub fn load_library(
        &mut self,
        font_data: &[u8],
        glyphs: Vec<RasterizedGlyph>,
        font_size: f32,
        dpi: f32,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
    ) -> Result<ProportionalLibraryInfo, String> {
        self.load_library_for_face(font_data, 0, glyphs, font_size, dpi, whitelist, blacklist)
    }

    /// Builds width-bucketed KD-Trees and extracts OpenType shaping rules from `face_index`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_library_for_face(
        &mut self,
        font_data: &[u8],
        face_index: u32,
        glyphs: Vec<RasterizedGlyph>,
        font_size: f32,
        dpi: f32,
        whitelist: Option<&str>,
        blacklist: Option<&str>,
    ) -> Result<ProportionalLibraryInfo, String> {
        let filtered = filter_proportional_glyphs(glyphs, whitelist, blacklist)?;
        let chars: Vec<char> = filtered.iter().map(|g| g.character).collect();
        let rules = ShapingRules::from_font_face(font_data, face_index, &chars, font_size, dpi);
        self.load_library_with_rules(filtered, rules)
    }

    /// Same as `load_library`, accepting pre-built `ShapingRules`.
    pub fn load_library_with_rules(
        &mut self,
        glyphs: Vec<RasterizedGlyph>,
        rules: ShapingRules,
    ) -> Result<ProportionalLibraryInfo, String> {
        self.buckets.clear();
        let valid_glyphs = filter_proportional_glyphs(glyphs, None, None)?;

        let cell_height = valid_glyphs
            .first()
            .map(|g| g.height as u32)
            .unwrap_or(1)
            .max(1);

        let mut min_adv = f32::INFINITY;
        let mut max_adv = 0.0f32;
        let mut sum_adv = 0.0f32;
        let mut grouped: BTreeMap<u32, Vec<RasterizedGlyph>> = BTreeMap::new();

        for g in valid_glyphs {
            min_adv = min_adv.min(g.advance_width);
            max_adv = max_adv.max(g.advance_width);
            sum_adv += g.advance_width;
            let bucket_w = g.advance_width.round().max(1.0) as u32;
            grouped.entry(bucket_w).or_default().push(g);
        }

        let total_loaded: usize = grouped.values().map(|v| v.len()).sum();
        let avg_adv = sum_adv / total_loaded.max(1) as f32;

        // Pass 1: Extract raw signatures per bucket (parallelized across glyphs when enabled)
        let mut min_density = f32::INFINITY;
        let mut max_density = 0.0f32;
        let mut pending_buckets = Vec::with_capacity(grouped.len());

        for (bucket_w, bucket_glyphs) in grouped {
            let extractor = FeatureExtractor::new(bucket_w, cell_height);
            #[cfg(feature = "parallel")]
            let extracted: Vec<(char, f32, FeatureSignature)> = bucket_glyphs
                .par_iter()
                .map(|g| {
                    let sig = extractor.extract_signature(g.width as u32, g.height as u32, &g.bitmap);
                    (g.character, g.advance_width, sig)
                })
                .collect();

            #[cfg(not(feature = "parallel"))]
            let extracted: Vec<(char, f32, FeatureSignature)> = bucket_glyphs
                .iter()
                .map(|g| {
                    let sig = extractor.extract_signature(g.width as u32, g.height as u32, &g.bitmap);
                    (g.character, g.advance_width, sig)
                })
                .collect();

            let mut adv_sum = 0.0f32;
            for (_, adv, sig) in &extracted {
                min_density = min_density.min(sig.raw_density);
                max_density = max_density.max(sig.raw_density);
                adv_sum += *adv;
            }

            let rep_adv = adv_sum / extracted.len().max(1) as f32;
            pending_buckets.push((bucket_w, rep_adv, extractor, extracted));
        }

        if !min_density.is_finite() {
            min_density = 0.0;
        }

        // Pass 2: Normalize all glyph features & 8x8 raster templates against global max_density
        for (bucket_w, rep_adv, extractor, extracted) in pending_buckets {
            let mut tree = KdTree::new(20);
            let mut glyphs_out = Vec::with_capacity(extracted.len());

            for (character, advance_width, mut sig) in extracted {
                FeatureExtractor::normalize_glyph_signature(&mut sig, max_density);
                let normalized_density = if max_density > 1e-4 {
                    (sig.raw_density / max_density).clamp(0.0, 1.0)
                } else {
                    0.0
                };

                let idx = glyphs_out.len();
                glyphs_out.push(ProportionalGlyph {
                    character,
                    advance_width,
                    raw_density: sig.raw_density,
                    normalized_density,
                    vector: sig.vector,
                    raster_8x8: sig.raster_8x8,
                });
                tree.add(sig.vector, idx).map_err(|e| {
                    format!(
                        "failed to insert glyph '{}' into bucket kd-tree: {:?}",
                        character, e
                    )
                })?;
            }

            self.buckets.push(WidthBucket {
                bucket_width: bucket_w,
                representative_advance: rep_adv,
                extractor,
                glyphs: glyphs_out,
                tree,
            });
        }

        let exact_cell_height = cell_height as f32;
        self.cell_height = cell_height;
        self.exact_cell_height = exact_cell_height;
        self.avg_advance_width = avg_adv;
        self.min_advance_width = min_adv;
        self.max_advance_width = max_adv;
        self.min_density = min_density;
        self.max_density = max_density;
        self.shaping = rules;

        Ok(ProportionalLibraryInfo {
            loaded_count: total_loaded,
            bucket_count: self.buckets.len(),
            cell_height,
            exact_cell_height,
            avg_advance_width: avg_adv,
            min_advance_width: min_adv,
            max_advance_width: max_adv,
            min_density,
            max_density,
            kerning_pairs: self.shaping.kerning_pair_count(),
            ligature_rules: self.shaping.ligature_count(),
        })
    }

    /// Global 1D Dynamic Programming (Viterbi) solver for an entire proportional text row.
    ///
    /// Precomputes Stage-1 KD-Tree recall + Stage-2 8x8 PSF raster RMSE for every `(x0, bucket)`
    /// in parallel (when `parallel` feature is enabled), then executes an area-weighted 1D DP
    /// pass minimizing `∑ actual_advance * match_error` with OpenType kerning/ligature fallback
    /// avoidance and sub-pixel right-edge alignment.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_row_dp<R: Rng>(
        &self,
        luma_raw: &[u8],
        luma_stride: usize,
        row_y0: usize,
        row_w: u32,
        target_width_px: f32,
        above_row: &[(f32, f32, char)],
        row_luma_bias: &[f32],
        top_k: usize,
        temp: f32,
        repeat_penalty: f32,
        kern_threshold_px: Option<f32>,
        rng: &mut R,
    ) -> Vec<ProportionalStep> {
        if self.buckets.is_empty() || row_w == 0 || self.cell_height == 0 {
            return Vec::new();
        }

        let effective_kern_threshold = kern_threshold_px
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(self.shaping.kern_threshold_px);

        let target_w_usize = target_width_px.round().max(1.0) as usize;
        let end_pad = (self.min_advance_width * 0.5).ceil() as usize + 2;
        let num_states = target_w_usize + end_pad + 1;
        let recall_base = top_k.max(4) + 12;
        let stop_expand_x = target_width_px - self.min_advance_width * 0.35;
        let active_x_limit = (stop_expand_x.ceil().max(1.0) as usize).min(row_w as usize);
        let num_buckets = self.buckets.len();

        // Build O(1) prefix-sum integral tables ONCE for the entire row strip.
        let integral = RowIntegralStrip::from_luma_row(
            luma_raw,
            luma_stride,
            row_y0,
            row_w as usize,
            self.cell_height,
        );

        let bucket_plans: Vec<(u32, BandHorizPlan)> = self
            .buckets
            .iter()
            .map(|b| {
                let patch_w = b.representative_advance.round().max(1.0) as u32;
                (patch_w, BandHorizPlan::new(patch_w))
            })
            .collect();

        struct ColScores {
            items: Vec<(f32, usize)>,
            ranges: Vec<(u32, u32)>,
        }

        // Helper scoring all `(x0, bucket)` pairs into a flat `(items, bucket_ranges)` buffer.
        let compute_col = |x0: usize| -> ColScores {
            let luma_bias = row_luma_bias.get(x0).copied().unwrap_or(0.0);
            let mut items: Vec<(f32, usize)> = Vec::with_capacity(num_buckets * 8);
            let mut ranges: Vec<(u32, u32)> = Vec::with_capacity(num_buckets);
            let mut stage1_buf: Vec<(f32, usize)> = Vec::with_capacity(64);

            for (b_idx, bucket) in self.buckets.iter().enumerate() {
                let start_off = items.len() as u32;
                let rep_adv = bucket.representative_advance;
                if x0 as f32 + rep_adv > target_width_px + end_pad as f32 + 2.0 {
                    ranges.push((start_off, 0));
                    continue;
                }

                let (patch_w, ref default_plan) = bucket_plans[b_idx];
                let actual_w = patch_w.min(row_w.saturating_sub(x0 as u32));
                if actual_w == 0 {
                    ranges.push((start_off, 0));
                    continue;
                }

                let sig = if actual_w == patch_w {
                    integral.extract_patch(x0, default_plan, luma_bias)
                } else {
                    let tail_plan = BandHorizPlan::new(actual_w);
                    integral.extract_patch(x0, &tail_plan, luma_bias)
                };

                let point = sanitize_point(&sig.vector);
                let mid_x = x0 as f32 + 0.5 * rep_adv;
                let above_char = find_char_at_x(above_row, mid_x);
                let g_len = bucket.glyphs.len();
                let k_bucket = recall_base.min(g_len);

                if g_len <= k_bucket {
                    // Small bucket (common for ASCII): score all glyphs directly without KD-Tree.
                    for (g_idx, g) in bucket.glyphs.iter().enumerate() {
                        let sq_dist = sq_dist_20(&point, &g.vector);
                        let feat_dist = sq_dist.max(0.0).sqrt() / FEATURE_DIST_NORM;
                        let ras_dist =
                            FeatureExtractor::raster_rmse(&sig.raster_8x8, &g.raster_8x8);
                        let above_rep = if repeat_penalty > 0.0
                            && g.character != ' '
                            && g.character != '\u{3000}'
                            && Some(g.character) == above_char
                        {
                            0.6 * repeat_penalty
                        } else {
                            0.0
                        };
                        let err = STAGE1_FEATURE_WEIGHT * feat_dist
                            + STAGE2_RASTER_WEIGHT * ras_dist
                            + above_rep;
                        items.push((err, g_idx));
                    }
                } else if g_len <= 64 {
                    stage1_buf.clear();
                    for (g_idx, g) in bucket.glyphs.iter().enumerate() {
                        stage1_buf.push((sq_dist_20(&point, &g.vector), g_idx));
                    }
                    stage1_buf.select_nth_unstable_by(k_bucket, |a, b| a.0.total_cmp(&b.0));
                    for &(sq_dist, g_idx) in &stage1_buf[..k_bucket] {
                        let g = &bucket.glyphs[g_idx];
                        let feat_dist = sq_dist.max(0.0).sqrt() / FEATURE_DIST_NORM;
                        let ras_dist =
                            FeatureExtractor::raster_rmse(&sig.raster_8x8, &g.raster_8x8);
                        let above_rep = if repeat_penalty > 0.0
                            && g.character != ' '
                            && g.character != '\u{3000}'
                            && Some(g.character) == above_char
                        {
                            0.6 * repeat_penalty
                        } else {
                            0.0
                        };
                        let err = STAGE1_FEATURE_WEIGHT * feat_dist
                            + STAGE2_RASTER_WEIGHT * ras_dist
                            + above_rep;
                        items.push((err, g_idx));
                    }
                } else {
                    let recalled = match bucket.tree.nearest(&point, k_bucket, &squared_euclidean) {
                        Ok(res) if !res.is_empty() => res,
                        _ => {
                            ranges.push((start_off, 0));
                            continue;
                        }
                    };
                    for &(sq_dist, &g_idx) in &recalled {
                        let g = &bucket.glyphs[g_idx];
                        let feat_dist = sq_dist.max(0.0).sqrt() / FEATURE_DIST_NORM;
                        let ras_dist =
                            FeatureExtractor::raster_rmse(&sig.raster_8x8, &g.raster_8x8);
                        let above_rep = if repeat_penalty > 0.0
                            && g.character != ' '
                            && g.character != '\u{3000}'
                            && Some(g.character) == above_char
                        {
                            0.6 * repeat_penalty
                        } else {
                            0.0
                        };
                        let err = STAGE1_FEATURE_WEIGHT * feat_dist
                            + STAGE2_RASTER_WEIGHT * ras_dist
                            + above_rep;
                        items.push((err, g_idx));
                    }
                }

                ranges.push((start_off, items.len() as u32 - start_off));
            }
            ColScores { items, ranges }
        };

        #[cfg(feature = "parallel")]
        let precomputed: Vec<ColScores> =
            (0..active_x_limit).into_par_iter().map(compute_col).collect();

        #[cfg(not(feature = "parallel"))]
        let precomputed: Vec<ColScores> = (0..active_x_limit).map(compute_col).collect();

        #[derive(Clone)]
        struct DpNode {
            cost: f32,
            bin_cmp_cost: f32,
            exact_x: f32,
            prev_state: usize,
            ch: char,
            norm_density: f32,
            actual_advance: f32,
            kern_px: f32,
            used_kern_fallback: bool,
            recent: [char; 3],
            recent_len: u8,
        }

        impl DpNode {
            fn unreachable() -> Self {
                Self {
                    cost: f32::INFINITY,
                    bin_cmp_cost: f32::INFINITY,
                    exact_x: 0.0,
                    prev_state: 0,
                    ch: ' ',
                    norm_density: 0.0,
                    actual_advance: 0.0,
                    kern_px: 0.0,
                    used_kern_fallback: false,
                    recent: [' '; 3],
                    recent_len: 0,
                }
            }
        }

        let mut dp = vec![DpNode::unreachable(); num_states];
        dp[0].cost = 0.0;
        dp[0].bin_cmp_cost = 0.0;
        dp[0].exact_x = 0.0;

        let fallback_penalty = 0.25 * self.avg_advance_width;
        let mut clean_list: Vec<(f32, f32, usize)> = Vec::with_capacity(recall_base);

        for x in 0..num_states {
            if !dp[x].cost.is_finite() {
                continue;
            }
            let exact_x = dp[x].exact_x;
            if exact_x >= stop_expand_x {
                continue;
            }

            let base_cost = dp[x].cost;
            let recent = dp[x].recent;
            let recent_len = dp[x].recent_len as usize;
            let prev_slice = &recent[..recent_len];
            let prev_char = if recent_len > 0 {
                Some(recent[recent_len - 1])
            } else {
                None
            };

            let x0 = (exact_x.round().clamp(0.0, (row_w - 1) as f32) as usize)
                .min(active_x_limit.saturating_sub(1));
            let col = &precomputed[x0];

            for (b_idx, bucket) in self.buckets.iter().enumerate() {
                let (start, len) = col.ranges[b_idx];
                if len == 0 {
                    continue;
                }
                let scored_list = &col.items[start as usize..(start + len) as usize];

                clean_list.clear();
                let mut best_fallback: Option<(f32, f32, bool, usize)> = None;

                for &(base_err, g_idx) in scored_list {
                    let g = &bucket.glyphs[g_idx];
                    let left_rep = if repeat_penalty > 0.0
                        && g.character != ' '
                        && g.character != '\u{3000}'
                        && Some(g.character) == prev_char
                    {
                        repeat_penalty
                    } else {
                        0.0
                    };
                    let err = base_err + left_rep;
                    let kern = prev_char.map_or(0.0, |p| self.shaping.kern_px(p, g.character));
                    let triggers_lig = self.shaping.triggers_ligature(prev_slice, g.character);
                    let triggers_kern = kern.abs() > effective_kern_threshold;

                    if !triggers_lig && !triggers_kern {
                        clean_list.push((err, kern, g_idx));
                    } else {
                        let cand_fb = (kern.abs(), err, triggers_lig, g_idx);
                        best_fallback = match best_fallback {
                            None => Some(cand_fb),
                            Some(cur) => {
                                let better = (!cand_fb.2 && cur.2)
                                    || (cand_fb.2 == cur.2
                                        && (cand_fb.0 < cur.0 - 1e-4
                                            || ((cand_fb.0 - cur.0).abs() <= 1e-4
                                                && cand_fb.1 < cur.1)));
                                if better {
                                    Some(cand_fb)
                                } else {
                                    Some(cur)
                                }
                            }
                        };
                    }
                }

                let (chosen_idx, chosen_err, chosen_kern, used_fallback) = if !clean_list.is_empty()
                {
                    clean_list.sort_by(|a, b| {
                        a.0.total_cmp(&b.0).then_with(|| {
                            bucket.glyphs[a.2]
                                .character
                                .cmp(&bucket.glyphs[b.2].character)
                        })
                    });
                    let pick_pos = if !temp.is_finite()
                        || temp < 0.01
                        || top_k <= 1
                        || clean_list.len() == 1
                    {
                        0
                    } else {
                        let k = top_k.min(clean_list.len());
                        sample_softmax_clean(&clean_list[..k], temp * 0.25, rng)
                    };
                    let (e, k_px, idx) = clean_list[pick_pos];
                    (idx, e, k_px, false)
                } else if let Some((_, e, _, idx)) = best_fallback {
                    let g = &bucket.glyphs[idx];
                    let k_px = prev_char.map_or(0.0, |p| self.shaping.kern_px(p, g.character));
                    (idx, e, k_px, true)
                } else {
                    continue;
                };

                let glyph = &bucket.glyphs[chosen_idx];
                let actual_adv = (glyph.advance_width + chosen_kern).max(1.0);
                let next_exact_x = exact_x + actual_adv;
                let nx = next_exact_x.round() as usize;
                if nx >= num_states {
                    continue;
                }

                let step_cost =
                    actual_adv * chosen_err + if used_fallback { fallback_penalty } else { 0.0 };
                let cand_cost = base_cost + step_cost;
                let cand_bin_cmp = cand_cost + chosen_err * (nx as f32 - next_exact_x);

                if cand_bin_cmp < dp[nx].bin_cmp_cost {
                    let (new_recent, new_len) = push_recent(recent, recent_len, glyph.character);
                    dp[nx] = DpNode {
                        cost: cand_cost,
                        bin_cmp_cost: cand_bin_cmp,
                        exact_x: next_exact_x,
                        prev_state: x,
                        ch: glyph.character,
                        norm_density: glyph.normalized_density,
                        actual_advance: actual_adv,
                        kern_px: chosen_kern,
                        used_kern_fallback: used_fallback,
                        recent: new_recent,
                        recent_len: new_len,
                    };
                }
            }
        }

        let end_window = (self.min_advance_width * 0.6).ceil() as usize + 2;
        let search_start = target_w_usize.saturating_sub(end_window);
        let end_gap_weight = 0.45f32;

        let mut best_end: Option<(usize, f32)> = None;
        for (s, node) in dp.iter().enumerate().take(num_states).skip(search_start) {
            if !node.cost.is_finite() || s == 0 || node.exact_x <= 0.0 {
                continue;
            }
            let gap = (node.exact_x - target_width_px).abs();
            let norm_cost = node.cost * (target_width_px / node.exact_x);
            let score = norm_cost + end_gap_weight * gap;
            if best_end.is_none_or(|(_, best_s)| score < best_s) {
                best_end = Some((s, score));
            }
        }

        let end_state = match best_end {
            Some((s, _)) => s,
            None => match (1..num_states).rev().find(|&s| dp[s].cost.is_finite()) {
                Some(s) => s,
                None => return Vec::new(),
            },
        };

        let mut steps = Vec::new();
        let mut cur = end_state;
        while cur > 0 {
            let node = &dp[cur];
            let prev = node.prev_state;
            steps.push(ProportionalStep {
                character: node.ch,
                normalized_density: node.norm_density,
                start_x: dp[prev].exact_x,
                actual_advance: node.actual_advance,
                kern_px: node.kern_px,
                used_kern_fallback: node.used_kern_fallback,
            });
            if prev == cur {
                break;
            }
            cur = prev;
        }
        steps.reverse();
        steps
    }

    /// Single-step greedy matching helper (useful for incremental queries and unit tests).
    #[allow(clippy::too_many_arguments)]
    pub fn match_step<R: Rng>(
        &self,
        row_luma: &GrayImage,
        cursor_x: f32,
        target_width_px: f32,
        prev_chars: &[char],
        top_k: usize,
        temp: f32,
        rng: &mut R,
    ) -> Option<ProportionalMatch> {
        let rem = target_width_px - cursor_x;
        if self.buckets.is_empty() || rem < self.min_advance_width * 0.5 {
            return None;
        }

        let row_w = row_luma.width();
        let row_h = row_luma.height();
        if row_w == 0 || row_h == 0 {
            return None;
        }

        let x0 = cursor_x.round().clamp(0.0, (row_w - 1) as f32) as usize;
        let prev_char = prev_chars.last().copied();
        let near_row_end = rem <= self.max_advance_width + self.min_advance_width * 0.5;
        let max_allowed_adv = rem + self.min_advance_width * 0.5;

        let mut eligible_buckets: Vec<usize> = self
            .buckets
            .iter()
            .enumerate()
            .filter(|(_, b)| b.representative_advance <= max_allowed_adv)
            .map(|(idx, _)| idx)
            .collect();

        if eligible_buckets.is_empty() {
            eligible_buckets.push(0);
        }

        struct Candidate<'a> {
            eff_dist: f32,
            kern: f32,
            triggers_lig: bool,
            triggers_kern: bool,
            glyph: &'a ProportionalGlyph,
        }

        let mut all_candidates: Vec<Candidate<'_>> = Vec::new();
        let k_per_bucket_base = top_k.max(4) + 12;
        let raw = row_luma.as_raw();
        let stride = row_w as usize;

        for b_idx in eligible_buckets {
            let bucket = &self.buckets[b_idx];
            let patch_w = bucket.representative_advance.round().max(1.0) as u32;
            let actual_w = patch_w.min(row_w.saturating_sub(x0 as u32));
            if actual_w == 0 {
                continue;
            }

            let sig = bucket
                .extractor
                .extract_from_strided(raw, stride, x0, 0, actual_w, row_h, 0.0);
            let point = sanitize_point(&sig.vector);
            let k_bucket = k_per_bucket_base.min(bucket.glyphs.len());
            let nearest = match bucket.tree.nearest(&point, k_bucket, &squared_euclidean) {
                Ok(res) => res,
                Err(_) => continue,
            };

            for (sq_dist, &g_idx) in nearest {
                let glyph = &bucket.glyphs[g_idx];
                let kern = prev_char.map_or(0.0, |p| self.shaping.kern_px(p, glyph.character));
                let adv_with_kern = (glyph.advance_width + kern).max(1.0);

                if near_row_end
                    && adv_with_kern > rem + self.min_advance_width * 0.6
                    && !all_candidates.is_empty()
                {
                    continue;
                }

                let feat_dist = sq_dist.max(0.0).sqrt() / FEATURE_DIST_NORM;
                let ras_dist = FeatureExtractor::raster_rmse(&sig.raster_8x8, &glyph.raster_8x8);
                let mut eff_dist =
                    STAGE1_FEATURE_WEIGHT * feat_dist + STAGE2_RASTER_WEIGHT * ras_dist;
                if near_row_end {
                    let gap_ratio = (rem - adv_with_kern).abs() / self.avg_advance_width.max(1.0);
                    eff_dist += 0.15 * gap_ratio;
                }

                let triggers_lig = self.shaping.triggers_ligature(prev_chars, glyph.character);
                let triggers_kern = kern.abs() > self.shaping.kern_threshold_px;

                all_candidates.push(Candidate {
                    eff_dist,
                    kern,
                    triggers_lig,
                    triggers_kern,
                    glyph,
                });
            }
        }

        if all_candidates.is_empty() {
            return None;
        }

        all_candidates.sort_by(|a, b| {
            a.eff_dist
                .total_cmp(&b.eff_dist)
                .then_with(|| a.glyph.character.cmp(&b.glyph.character))
        });

        let clean: Vec<&Candidate<'_>> = all_candidates
            .iter()
            .filter(|c| !c.triggers_lig && !c.triggers_kern)
            .collect();

        if !clean.is_empty() {
            let k_final = top_k.max(1).min(clean.len());
            let chosen = if !temp.is_finite() || temp < 0.01 || k_final <= 1 {
                clean[0]
            } else {
                let scored: Vec<(f32, usize)> = clean[..k_final]
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (c.eff_dist, i))
                    .collect();
                let picked_idx = sample_softmax(&scored, temp * 0.35, rng);
                clean[picked_idx]
            };

            return Some(ProportionalMatch {
                character: chosen.glyph.character,
                normalized_density: chosen.glyph.normalized_density,
                actual_advance: (chosen.glyph.advance_width + chosen.kern).max(1.0),
                kern_px: chosen.kern,
                used_kern_fallback: false,
            });
        }

        let best_non_lig = all_candidates
            .iter()
            .filter(|c| !c.triggers_lig)
            .min_by(|a, b| {
                a.kern
                    .abs()
                    .total_cmp(&b.kern.abs())
                    .then_with(|| a.eff_dist.total_cmp(&b.eff_dist))
            });

        let chosen = best_non_lig.unwrap_or(&all_candidates[0]);
        Some(ProportionalMatch {
            character: chosen.glyph.character,
            normalized_density: chosen.glyph.normalized_density,
            actual_advance: (chosen.glyph.advance_width + chosen.kern).max(1.0),
            kern_px: chosen.kern,
            used_kern_fallback: true,
        })
    }
}

fn push_recent(recent: [char; 3], len: usize, ch: char) -> ([char; 3], u8) {
    if len < 3 {
        let mut out = recent;
        out[len] = ch;
        (out, (len + 1) as u8)
    } else {
        ([recent[1], recent[2], ch], 3)
    }
}

fn find_char_at_x(above_row: &[(f32, f32, char)], x: f32) -> Option<char> {
    if above_row.is_empty() {
        return None;
    }
    let idx = above_row.partition_point(|&(_, end_x, _)| end_x <= x);
    if let Some(&(start_x, end_x, ch)) = above_row.get(idx) {
        if x >= start_x && x <= end_x {
            return Some(ch);
        }
    }
    None
}

fn sanitize_point(src: &[f32; 20]) -> [f32; 20] {
    let mut point = [0.0f32; 20];
    for (dst, &v) in point.iter_mut().zip(src.iter()) {
        *dst = if v.is_finite() { v } else { 0.0 };
    }
    point
}

fn filter_proportional_glyphs(
    glyphs: Vec<RasterizedGlyph>,
    whitelist: Option<&str>,
    blacklist: Option<&str>,
) -> Result<Vec<RasterizedGlyph>, String> {
    let whitelist_set: Option<HashSet<char>> = whitelist.map(|s| s.chars().collect());
    let blacklist_set: Option<HashSet<char>> = blacklist.map(|s| s.chars().collect());

    let mut out = Vec::with_capacity(glyphs.len());
    for g in glyphs {
        if g.width == 0 || g.height == 0 || !g.advance_width.is_finite() || g.advance_width <= 0.0 {
            continue;
        }
        if let Some(ref ws) = whitelist_set {
            if !ws.contains(&g.character) {
                continue;
            }
        }
        if let Some(ref bs) = blacklist_set {
            if bs.contains(&g.character) {
                continue;
            }
        }
        out.push(g);
    }
    if out.is_empty() {
        return Err("no valid characters left after filtering".to_string());
    }
    Ok(out)
}

#[inline(always)]
fn sq_dist_20(a: &[f32; 20], b: &[f32; 20]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..20 {
        let d = a[i] - b[i];
        sum += d * d;
    }
    sum
}

fn sample_softmax<R: Rng>(candidates: &[(f32, usize)], temp: f32, rng: &mut R) -> usize {
    let max_neg_dist = -candidates[0].0 / temp;
    let mut stack_w = [0.0f32; 64];
    let n = candidates.len();
    if n <= stack_w.len() {
        let mut total_w = 0.0f32;
        for (i, &(dist, _)) in candidates.iter().enumerate() {
            let w = ((-dist / temp) - max_neg_dist).exp();
            let safe_w = if w.is_finite() { w } else { 0.0 };
            stack_w[i] = safe_w;
            total_w += safe_w;
        }
        if total_w <= 0.0 || !total_w.is_finite() {
            return candidates[0].1;
        }
        let mut r = rng.gen::<f32>() * total_w;
        for (i, &w) in stack_w[..n].iter().enumerate() {
            r -= w;
            if r <= 0.0 {
                return candidates[i].1;
            }
        }
        return candidates[0].1;
    }

    let mut weights = Vec::with_capacity(n);
    for &(dist, _) in candidates {
        let w = ((-dist / temp) - max_neg_dist).exp();
        weights.push(if w.is_finite() { w } else { 0.0 });
    }

    let total_w: f32 = weights.iter().sum();
    if total_w <= 0.0 || !total_w.is_finite() {
        return candidates[0].1;
    }

    let mut r = rng.gen::<f32>() * total_w;
    for (i, &w) in weights.iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return candidates[i].1;
        }
    }
    candidates[0].1
}

fn sample_softmax_clean<R: Rng>(clean: &[(f32, f32, usize)], temp: f32, rng: &mut R) -> usize {
    let max_neg_dist = -clean[0].0 / temp;
    let mut stack_w = [0.0f32; 64];
    let n = clean.len().min(stack_w.len());
    let mut total_w = 0.0f32;
    for (i, &(dist, _, _)) in clean[..n].iter().enumerate() {
        let w = ((-dist / temp) - max_neg_dist).exp();
        let safe_w = if w.is_finite() { w } else { 0.0 };
        stack_w[i] = safe_w;
        total_w += safe_w;
    }
    if total_w <= 0.0 || !total_w.is_finite() {
        return 0;
    }
    let mut r = rng.gen::<f32>() * total_w;
    for (i, &w) in stack_w[..n].iter().enumerate() {
        r -= w;
        if r <= 0.0 {
            return i;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;

    fn make_glyph(ch: char, width: usize, height: usize, fill: u8) -> RasterizedGlyph {
        RasterizedGlyph {
            character: ch,
            width,
            height,
            advance_width: width as f32,
            bitmap: vec![fill; width * height],
        }
    }

    #[test]
    fn dual_width_self_healing_returns_dominant_cell_width_and_warning() {
        let mut glyphs = vec![
            make_glyph('\u{0301}', 0, 16, 0),
            make_glyph('a', 8, 16, 100),
            make_glyph('b', 8, 16, 120),
        ];
        for (i, c) in ['一', '二', '三', '四', '五', '六', '七', '八'].iter().enumerate() {
            glyphs.push(make_glyph(*c, 16, 16, (i as u8 + 1) * 20));
        }

        let mut matcher = CharacterMatcher::new((8, 16));
        let info = matcher.load_library(glyphs, None, None).unwrap();

        assert_eq!(info.cell_width, 16);
        assert_eq!(info.cell_height, 16);
        assert_eq!(info.loaded_count, 8);
        assert_eq!(info.discarded_count, 2);
        assert!(info.warning.is_some());
        assert_eq!(matcher.cell_width, 16);
        assert_eq!(matcher.extractor.grid_size(), (24, 24));
    }

    #[test]
    fn proportional_font_is_rejected_in_mono_mode() {
        let glyphs = vec![
            make_glyph('i', 4, 16, 80),
            make_glyph('a', 8, 16, 120),
            make_glyph('W', 12, 16, 180),
        ];
        let mut matcher = CharacterMatcher::new((8, 16));
        assert!(matcher.load_library(glyphs, None, None).is_err());
    }

    #[test]
    fn density_normalization_maps_midtones_and_highlights_accurately() {
        let glyphs = vec![
            make_glyph(' ', 8, 16, 0),
            make_glyph('.', 8, 16, 15),
            make_glyph('+', 8, 16, 45),
            make_glyph('@', 8, 16, 90),
        ];
        let mut matcher = CharacterMatcher::new((8, 16));
        let info = matcher.load_library(glyphs, None, None).unwrap();
        assert!(info.max_density > 0.30 && info.max_density < 0.40);
        assert!(info.warning.is_none());

        let mid_tile = vec![128u8; 8 * 16];
        let sig = matcher.extractor.extract_signature(8, 16, &mid_tile);
        let mut rng = StdRng::seed_from_u64(1);
        let best = matcher
            .find_match_refined(&sig, 1, 0.0, &[], 0.0, &mut rng)
            .unwrap();
        assert_eq!(best.character, '+');

        let bright_tile = vec![245u8; 8 * 16];
        let bright_sig = matcher.extractor.extract_signature(8, 16, &bright_tile);
        let best_bright = matcher
            .find_match_refined(&bright_sig, 1, 0.0, &[], 0.0, &mut rng)
            .unwrap();
        assert_eq!(best_bright.character, '@');

        let dark_tile = vec![0u8; 8 * 16];
        let dark_sig = matcher.extractor.extract_signature(8, 16, &dark_tile);
        let best_dark = matcher
            .find_match_refined(&dark_sig, 1, 0.0, &[], 0.0, &mut rng)
            .unwrap();
        assert_eq!(best_dark.character, ' ');
    }

    #[test]
    fn seeded_sampling_is_reproducible() {
        let glyphs = vec![
            make_glyph(' ', 8, 16, 0),
            make_glyph('-', 8, 16, 40),
            make_glyph('=', 8, 16, 45),
            make_glyph('+', 8, 16, 50),
            make_glyph('@', 8, 16, 90),
        ];
        let mut matcher = CharacterMatcher::new((8, 16));
        matcher.load_library(glyphs, None, None).unwrap();
        let tile = vec![120u8; 8 * 16];
        let sig = matcher.extractor.extract_signature(8, 16, &tile);

        let mut rng1 = StdRng::seed_from_u64(42);
        let mut rng2 = StdRng::seed_from_u64(42);
        let seq1: Vec<char> = (0..10)
            .map(|_| {
                matcher
                    .find_match_refined(&sig, 3, 0.15, &[], 0.0, &mut rng1)
                    .unwrap()
                    .character
            })
            .collect();
        let seq2: Vec<char> = (0..10)
            .map(|_| {
                matcher
                    .find_match_refined(&sig, 3, 0.15, &[], 0.0, &mut rng2)
                    .unwrap()
                    .character
            })
            .collect();
        assert_eq!(seq1, seq2);
    }

    #[test]
    fn proportional_matcher_avoids_ligature_and_kerning_pairs_via_fallback() {
        let glyphs = vec![
            make_glyph(' ', 4, 16, 0),
            make_glyph('i', 4, 16, 100),
            make_glyph('l', 4, 16, 98),
            make_glyph('V', 10, 16, 100),
            make_glyph('U', 10, 16, 98),
        ];
        let mut kerns = HashMap::new();
        kerns.insert(('A', 'V'), -1.8);
        let rules = ShapingRules::from_manual(kerns, vec![vec!['f', 'i']], 0.25);

        let mut matcher = ProportionalMatcher::new();
        let info = matcher.load_library_with_rules(glyphs, rules).unwrap();
        assert_eq!(info.bucket_count, 2);

        let row = GrayImage::from_pixel(40, 16, image::Luma([255]));
        let mut rng = StdRng::seed_from_u64(7);

        let m1 = matcher
            .match_step(&row, 0.0, 40.0, &['f'], 4, 0.0, &mut rng)
            .unwrap();
        assert_ne!(m1.character, 'i');
        assert!(!m1.used_kern_fallback);

        let m2 = matcher
            .match_step(&row, 0.0, 40.0, &['A'], 4, 0.0, &mut rng)
            .unwrap();
        assert_ne!(m2.character, 'V');
        assert!(!m2.used_kern_fallback);
    }

    #[test]
    fn proportional_matcher_falls_back_to_min_kern_when_all_candidates_kern() {
        let glyphs = vec![
            make_glyph('V', 8, 16, 100),
            make_glyph('Y', 8, 16, 95),
        ];
        let mut kerns = HashMap::new();
        kerns.insert(('A', 'V'), -2.0);
        kerns.insert(('A', 'Y'), -0.5);
        let rules = ShapingRules::from_manual(kerns, vec![], 0.25);

        let mut matcher = ProportionalMatcher::new();
        matcher.load_library_with_rules(glyphs, rules).unwrap();

        let row = GrayImage::from_pixel(20, 16, image::Luma([255]));
        let mut rng = StdRng::seed_from_u64(1);

        let m = matcher
            .match_step(&row, 0.0, 20.0, &['A'], 2, 0.0, &mut rng)
            .unwrap();
        assert_eq!(m.character, 'Y');
        assert!(m.used_kern_fallback);
        assert!((m.actual_advance - 7.5).abs() < 1e-4);
    }

    #[test]
    fn dp_solver_aligns_to_vertical_image_edge_without_narrow_bias() {
        let glyphs = vec![
            make_glyph(' ', 5, 16, 0),
            make_glyph('_', 10, 16, 0),
            make_glyph('i', 5, 16, 100),
            make_glyph('W', 10, 16, 100),
        ];
        let mut matcher = ProportionalMatcher::new();
        matcher
            .load_library_with_rules(glyphs, ShapingRules::default())
            .unwrap();

        let mut row_raw = vec![0u8; 40 * 16];
        for y in 0..16 {
            for x in 20..40 {
                row_raw[y * 40 + x] = 255;
            }
        }
        let mut rng = StdRng::seed_from_u64(42);
        let steps = matcher.solve_row_dp(
            &row_raw,
            40,
            0,
            40,
            40.0,
            &[],
            &[],
            1,
            0.0,
            0.0,
            None,
            &mut rng,
        );
        let end_x: f32 = steps.iter().map(|s| s.actual_advance).sum();
        assert!((end_x - 40.0).abs() <= 0.5, "Expected end_x ≈ 40, got {}", end_x);
        for s in &steps {
            if s.start_x + s.actual_advance <= 20.1 {
                assert!(s.character == ' ' || s.character == '_');
            } else if s.start_x >= 19.9 {
                assert!(s.character == 'i' || s.character == 'W');
            }
        }
    }
}
