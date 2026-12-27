use std::collections::{HashMap, HashSet};
use ttf_parser::gpos::{PairAdjustment, PositioningSubtable};
use ttf_parser::gsub::SubstitutionSubtable;
use ttf_parser::kern;
use ttf_parser::{Face, GlyphId, Tag};

/// Default pixel threshold above which a kerning adjustment triggers candidate fallback.
pub const DEFAULT_KERN_THRESHOLD_PX: f32 = 0.25;

/// Pre-extracted OpenType / TrueType shaping rules (kerning pairs and standard ligatures)
/// scoped to the active character library.
///
/// Used during proportional layout to proactively avoid character combinations that would
/// trigger kerning shifts or ligature substitutions in downstream renderers (browsers,
/// Word, Figma, rich-text editors), keeping line widths consistent regardless of whether
/// the viewer enables OpenType shaping.
#[derive(Debug, Clone)]
pub struct ShapingRules {
    /// Pair kerning adjustments in pixels at the active `(font_size, dpi)`.
    kerning_px: HashMap<(char, char), f32>,
    /// Multi-character ligature sequences (e.g. `['f', 'i']`, `['f', 'f', 'l']`).
    ligatures: HashSet<Vec<char>>,
    /// Maximum character length among extracted ligature sequences (0 if none).
    max_ligature_len: usize,
    /// Minimum absolute kerning shift (in px) that triggers candidate fallback.
    pub kern_threshold_px: f32,
}

impl Default for ShapingRules {
    fn default() -> Self {
        Self {
            kerning_px: HashMap::new(),
            ligatures: HashSet::new(),
            max_ligature_len: 0,
            kern_threshold_px: DEFAULT_KERN_THRESHOLD_PX,
        }
    }
}

impl ShapingRules {
    /// Extracts `GPOS` pair kerning (falling back to legacy `kern` table when `GPOS` has no
    /// `kern` feature) and `GSUB` default ligatures (`liga`, `clig`, `rlig`) from face `0` of
    /// raw font bytes for the specified character set at `(font_size, dpi)`.
    pub fn from_font(font_data: &[u8], chars: &[char], font_size: f32, dpi: f32) -> Self {
        Self::from_font_face(font_data, 0, chars, font_size, dpi)
    }

    /// Extracts `GPOS`/`kern` kerning and `GSUB` ligatures from a specific `face_index` inside
    /// a standalone font or TTC/OTC collection.
    pub fn from_font_face(
        font_data: &[u8],
        face_index: u32,
        chars: &[char],
        font_size: f32,
        dpi: f32,
    ) -> Self {
        let mut rules = Self::default();
        if font_data.is_empty() || chars.is_empty() || !font_size.is_finite() || !dpi.is_finite() {
            return rules;
        }

        let face = match Face::from_slice(font_data, face_index) {
            Ok(f) => f,
            Err(_) => return rules,
        };

        let upem = face.units_per_em();
        if upem == 0 {
            return rules;
        }
        let px = font_size * (dpi / 72.0);
        let scale = px / upem as f32;

        // Build bidirectional mapping between GlyphId and loaded chars
        let mut char_to_gid: Vec<(char, GlyphId)> = Vec::with_capacity(chars.len());
        let mut gid_to_chars: HashMap<GlyphId, Vec<char>> = HashMap::with_capacity(chars.len());
        for &c in chars {
            if let Some(gid) = face.glyph_index(c) {
                char_to_gid.push((c, gid));
                gid_to_chars.entry(gid).or_default().push(c);
            }
        }

        let tables = face.tables();

        // 1. Extract Ligatures from GSUB (`liga`, `clig`, `rlig`)
        if let Some(gsub) = tables.gsub {
            let lig_tags = [
                Tag::from_bytes(b"liga"),
                Tag::from_bytes(b"clig"),
                Tag::from_bytes(b"rlig"),
            ];
            let mut lookup_indices = HashSet::new();
            for feature in gsub.features {
                if lig_tags.contains(&feature.tag) {
                    for idx in feature.lookup_indices {
                        lookup_indices.insert(idx);
                    }
                }
            }

            let mut sorted_lookups: Vec<u16> = lookup_indices.into_iter().collect();
            sorted_lookups.sort_unstable();

            for lookup_idx in sorted_lookups {
                let lookup = match gsub.lookups.get(lookup_idx) {
                    Some(l) => l,
                    None => continue,
                };
                for subtable in lookup.subtables.into_iter::<SubstitutionSubtable>() {
                    if let SubstitutionSubtable::Ligature(lig_sub) = subtable {
                        for (&first_gid, first_chars) in &gid_to_chars {
                            let cov_idx = match lig_sub.coverage.get(first_gid) {
                                Some(i) => i,
                                None => continue,
                            };
                            let lig_set = match lig_sub.ligature_sets.get(cov_idx) {
                                Some(s) => s,
                                None => continue,
                            };
                            for i in 0..lig_set.len() {
                                let lig = match lig_set.get(i) {
                                    Some(l) => l,
                                    None => continue,
                                };
                                if lig.components.is_empty() {
                                    continue;
                                }
                                // Check whether all component glyphs exist in our active charset
                                let mut component_char_lists: Vec<&Vec<char>> =
                                    Vec::with_capacity(lig.components.len() as usize + 1);
                                component_char_lists.push(first_chars);
                                let mut all_present = true;
                                for comp_gid in lig.components {
                                    if let Some(c_list) = gid_to_chars.get(&comp_gid) {
                                        component_char_lists.push(c_list);
                                    } else {
                                        all_present = false;
                                        break;
                                    }
                                }
                                if !all_present {
                                    continue;
                                }

                                // Expand character combinations (typically 1 char per glyph ID)
                                let mut seqs: Vec<Vec<char>> = vec![Vec::with_capacity(component_char_lists.len())];
                                for c_list in component_char_lists {
                                    let mut next_seqs = Vec::with_capacity(seqs.len() * c_list.len());
                                    for prefix in &seqs {
                                        for &ch in c_list {
                                            let mut s = prefix.clone();
                                            s.push(ch);
                                            next_seqs.push(s);
                                        }
                                    }
                                    seqs = next_seqs;
                                    if seqs.len() > 64 {
                                        break;
                                    }
                                }
                                for seq in seqs {
                                    rules.max_ligature_len = rules.max_ligature_len.max(seq.len());
                                    rules.ligatures.insert(seq);
                                }
                            }
                        }
                    }
                }
            }
        }

        // 2. Extract Pair Kerning: prefer GPOS `kern` feature, fall back to legacy `kern` table
        let mut found_gpos_kern = false;
        if let Some(gpos) = tables.gpos {
            let kern_tag = Tag::from_bytes(b"kern");
            let mut lookup_indices = HashSet::new();
            for feature in gpos.features {
                if feature.tag == kern_tag {
                    for idx in feature.lookup_indices {
                        lookup_indices.insert(idx);
                    }
                }
            }

            if !lookup_indices.is_empty() {
                found_gpos_kern = true;
                let mut sorted_lookups: Vec<u16> = lookup_indices.into_iter().collect();
                sorted_lookups.sort_unstable();

                // Accumulate kerning in font design units across lookups
                let mut pair_units: HashMap<(char, char), i32> = HashMap::new();

                for lookup_idx in sorted_lookups {
                    let lookup = match gpos.lookups.get(lookup_idx) {
                        Some(l) => l,
                        None => continue,
                    };
                    for subtable in lookup.subtables.into_iter::<PositioningSubtable>() {
                        if let PositioningSubtable::Pair(pair_adj) = subtable {
                            match pair_adj {
                                PairAdjustment::Format1 { coverage, sets } => {
                                    for &(c1, g1) in &char_to_gid {
                                        let cov_idx = match coverage.get(g1) {
                                            Some(i) => i,
                                            None => continue,
                                        };
                                        let pair_set = match sets.get(cov_idx) {
                                            Some(ps) => ps,
                                            None => continue,
                                        };
                                        for &(c2, g2) in &char_to_gid {
                                            if let Some((v1, v2)) = pair_set.get(g2) {
                                                let delta =
                                                    v1.x_advance as i32 + v2.x_advance as i32;
                                                if delta != 0 {
                                                    *pair_units.entry((c1, c2)).or_insert(0) +=
                                                        delta;
                                                }
                                            }
                                        }
                                    }
                                }
                                PairAdjustment::Format2 {
                                    coverage,
                                    classes,
                                    matrix,
                                } => {
                                    // Filter to only covered first glyphs, and group second glyphs by class
                                    // so large CJK charsets remain O(|covered| * |non_empty_classes|).
                                    let mut left_by_class: HashMap<u16, Vec<char>> = HashMap::new();
                                    for &(c1, g1) in &char_to_gid {
                                        if coverage.contains(g1) {
                                            let cls1 = classes.0.get(g1);
                                            left_by_class.entry(cls1).or_default().push(c1);
                                        }
                                    }
                                    if left_by_class.is_empty() {
                                        continue;
                                    }

                                    let mut right_by_class: HashMap<u16, Vec<char>> =
                                        HashMap::new();
                                    for &(c2, g2) in &char_to_gid {
                                        let cls2 = classes.1.get(g2);
                                        right_by_class.entry(cls2).or_default().push(c2);
                                    }

                                    for (&cls1, left_chars) in &left_by_class {
                                        for (&cls2, right_chars) in &right_by_class {
                                            if let Some((v1, v2)) = matrix.get((cls1, cls2)) {
                                                let delta =
                                                    v1.x_advance as i32 + v2.x_advance as i32;
                                                if delta != 0 {
                                                    for &c1 in left_chars {
                                                        for &c2 in right_chars {
                                                            *pair_units
                                                                .entry((c1, c2))
                                                                .or_insert(0) += delta;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                for (pair, units) in pair_units {
                    if units != 0 {
                        rules.kerning_px.insert(pair, units as f32 * scale);
                    }
                }
            }
        }

        if !found_gpos_kern {
            if let Some(kern) = tables.kern {
                let mut pair_units: HashMap<(char, char), i32> = HashMap::new();
                for subtable in kern.subtables {
                    if !subtable.horizontal || subtable.variable || subtable.has_cross_stream {
                        continue;
                    }
                    match subtable.format {
                        kern::Format::Format0(ref sub0) => {
                            // O(|pairs|) scan avoids O(|charset|^2) blowup on large CJK fonts
                            for pair in sub0.pairs {
                                if pair.value == 0 {
                                    continue;
                                }
                                if let (Some(left_chars), Some(right_chars)) = (
                                    gid_to_chars.get(&pair.left()),
                                    gid_to_chars.get(&pair.right()),
                                ) {
                                    for &c1 in left_chars {
                                        for &c2 in right_chars {
                                            *pair_units.entry((c1, c2)).or_insert(0) +=
                                                pair.value as i32;
                                        }
                                    }
                                }
                            }
                        }
                        _ => {
                            // Guard rare Format2/Format3 subtables against quadratic blowup on huge charsets
                            if char_to_gid.len() <= 2048 {
                                for &(c1, g1) in &char_to_gid {
                                    for &(c2, g2) in &char_to_gid {
                                        if let Some(val) = subtable.glyphs_kerning(g1, g2) {
                                            if val != 0 {
                                                *pair_units.entry((c1, c2)).or_insert(0) +=
                                                    val as i32;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                for (pair, units) in pair_units {
                    if units != 0 {
                        rules.kerning_px.insert(pair, units as f32 * scale);
                    }
                }
            }
        }

        rules
    }

    /// Creates synthetic shaping rules for unit testing without requiring an external font file.
    pub fn from_manual(
        kerning_px: HashMap<(char, char), f32>,
        ligatures: Vec<Vec<char>>,
        kern_threshold_px: f32,
    ) -> Self {
        let max_ligature_len = ligatures.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            kerning_px,
            ligatures: ligatures.into_iter().collect(),
            max_ligature_len,
            kern_threshold_px,
        }
    }

    /// Returns the horizontal kerning adjustment in pixels for `(left, right)`, or `0.0`.
    #[inline]
    pub fn kern_px(&self, left: char, right: char) -> f32 {
        self.kerning_px.get(&(left, right)).copied().unwrap_or(0.0)
    }

    /// Returns `true` if appending `candidate` after `prev_char` triggers a kerning shift
    /// exceeding `self.kern_threshold_px`.
    #[inline]
    pub fn triggers_kerning(&self, prev_char: Option<char>, candidate: char) -> bool {
        match prev_char {
            Some(prev) => self.kern_px(prev, candidate).abs() > self.kern_threshold_px,
            None => false,
        }
    }

    /// Returns `true` if appending `candidate` after `prev_chars` completes any extracted
    /// OpenType ligature sequence (e.g., `prev_chars = [..., 'f']`, `candidate = 'i'` -> `fi`).
    pub fn triggers_ligature(&self, prev_chars: &[char], candidate: char) -> bool {
        if self.max_ligature_len < 2 || prev_chars.is_empty() {
            return false;
        }
        let max_prefix = (self.max_ligature_len - 1).min(prev_chars.len());
        let mut probe = Vec::with_capacity(self.max_ligature_len);
        for prefix_len in 1..=max_prefix {
            probe.clear();
            let start = prev_chars.len() - prefix_len;
            probe.extend_from_slice(&prev_chars[start..]);
            probe.push(candidate);
            if self.ligatures.contains(&probe) {
                return true;
            }
        }
        false
    }

    pub fn kerning_pair_count(&self) -> usize {
        self.kerning_px.len()
    }

    pub fn ligature_count(&self) -> usize {
        self.ligatures.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_kerning_above_threshold_and_ignores_tiny_kern() {
        let mut kerns = HashMap::new();
        kerns.insert(('A', 'V'), -1.2);
        kerns.insert(('a', 'e'), -0.1);
        let rules = ShapingRules::from_manual(kerns, vec![], 0.25);

        assert!(rules.triggers_kerning(Some('A'), 'V'));
        assert!(!rules.triggers_kerning(Some('a'), 'e'));
        assert!(!rules.triggers_kerning(None, 'V'));
        assert!((rules.kern_px('A', 'V') - (-1.2)).abs() < 1e-6);
    }

    #[test]
    fn detects_two_and_three_char_ligatures() {
        let rules = ShapingRules::from_manual(
            HashMap::new(),
            vec![vec!['f', 'i'], vec!['f', 'f', 'l']],
            0.25,
        );

        assert!(rules.triggers_ligature(&['a', 'f'], 'i'));
        assert!(!rules.triggers_ligature(&['a', 'f'], 'o'));
        assert!(rules.triggers_ligature(&['x', 'f', 'f'], 'l'));
        assert!(!rules.triggers_ligature(&['x', 'f'], 'l'));
    }
}
