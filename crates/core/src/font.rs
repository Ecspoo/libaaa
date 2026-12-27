use skrifa::instance::{Location, Size};
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::raw::tables::mvar::tags::{HASC, HDSC, HLGP};
use skrifa::raw::tables::os2::SelectionFlags;
use skrifa::raw::types::Tag;
use skrifa::raw::{FileRef, TableProvider};
use skrifa::string::StringId;
use skrifa::{FontRef, MetadataProvider};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::sync::Arc;
use zeno::{Command, Format, Mask, Origin, Scratch, Vector};

/// A single OpenType variation axis setting (e.g. `wght = 700.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FontVariation {
    pub tag: [u8; 4],
    pub value: f32,
}

impl FontVariation {
    pub fn new(tag: [u8; 4], value: f32) -> Self {
        Self { tag, value }
    }

    pub fn from_tag_str(tag: &str, value: f32) -> Result<Self, String> {
        let bytes = tag.trim().as_bytes();
        if bytes.len() != 4 || !bytes.iter().all(|b| b.is_ascii_graphic() || *b == b' ') {
            return Err(format!(
                "invalid OpenType variation axis tag '{}': expected 4 ASCII characters",
                tag
            ));
        }
        if !value.is_finite() {
            return Err(format!(
                "invalid variation value for '{}': must be finite",
                tag
            ));
        }
        Ok(Self {
            tag: [bytes[0], bytes[1], bytes[2], bytes[3]],
            value,
        })
    }

    pub fn tag_str(&self) -> String {
        String::from_utf8_lossy(&self.tag).into_owned()
    }
}

/// Parses a comma-separated variation string such as `"wght=700,wdth=100"` into `FontVariation`s.
/// Empty or whitespace-only input returns an empty vector.
pub fn parse_variations(spec: &str) -> Result<Vec<FontVariation>, String> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let item = part.trim();
        if item.is_empty() {
            continue;
        }
        let (tag_str, val_str) = item.split_once('=').ok_or_else(|| {
            format!(
                "invalid variation setting '{}': expected format 'tag=value' (e.g. 'wght=700')",
                item
            )
        })?;
        let value: f32 = val_str.trim().parse().map_err(|_| {
            format!(
                "invalid numeric value '{}' for variation axis '{}'",
                val_str.trim(),
                tag_str.trim()
            )
        })?;
        out.push(FontVariation::from_tag_str(tag_str, value)?);
    }
    Ok(out)
}

/// Options controlling which font face and variable-font axis coordinates to load.
#[derive(Debug, Clone, Default)]
pub struct FontLoadOptions {
    /// Zero-based face index inside a TTC/OTC font collection (`0` for single-face fonts).
    pub face_index: u32,
    /// OpenType variation axis coordinates (ignored silently on static fonts; out-of-range
    /// coordinates are clamped to each axis's `[min, max]` range).
    pub variations: Vec<FontVariation>,
}

/// Resolved vertical line-height metrics in pixels for a font face at a specific pixel size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedLineMetrics {
    /// Rounded integer cell height (`>= 1`) used for glyph rasterization and feature grids.
    pub cell_height: usize,
    /// Exact floating-point line height (`>= 1.0`) used for accurate row-count and aspect math.
    pub exact_line_height_px: f32,
    /// Baseline Y coordinate in pixels from the top of the `cell_height` raster cell.
    pub baseline_y: f32,
}

/// Strategy used to compute the vertical line height (`cell_height`) from font metrics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum LineHeightMode {
    /// Always uses `hhea` horizontal line metrics (`round(ascent - descent + line_gap)`).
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

/// Metadata describing a single variation axis in a variable font.
#[derive(Debug, Clone)]
pub struct FontAxisInfo {
    pub tag: String,
    pub name: String,
    pub min: f32,
    pub default: f32,
    pub max: f32,
    pub hidden: bool,
}

/// Metadata describing a named instance (e.g. `Light`, `Regular`, `Bold`) in a variable font.
#[derive(Debug, Clone)]
pub struct FontNamedInstanceInfo {
    pub name: String,
    pub coords: Vec<(String, f32)>,
}

/// Metadata describing a single face inside a standalone font or TTC/OTC collection.
#[derive(Debug, Clone)]
pub struct FontFaceInfo {
    pub index: u32,
    pub family: String,
    pub style: String,
    pub is_monospace: bool,
    pub is_variable: bool,
    pub axes: Vec<FontAxisInfo>,
    pub named_instances: Vec<FontNamedInstanceInfo>,
}

/// Metadata returned by `inspect_font` for a single font file or TTC/OTC collection.
#[derive(Debug, Clone)]
pub struct FontCollectionInfo {
    pub is_collection: bool,
    pub faces: Vec<FontFaceInfo>,
}

impl FontCollectionInfo {
    /// Serializes this inspection report to a compact JSON string (zero external JSON deps).
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        let _ = write!(
            out,
            r#"{{"isCollection":{},"faces":["#,
            self.is_collection
        );
        for (i, face) in self.faces.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, r#"{{"index":{},"family":"#, face.index);
            push_json_str(&mut out, &face.family);
            out.push_str(r#","style":"#);
            push_json_str(&mut out, &face.style);
            let _ = write!(
                out,
                r#","isMonospace":{},"isVariable":{},"axes":["#,
                face.is_monospace, face.is_variable
            );
            for (ai, axis) in face.axes.iter().enumerate() {
                if ai > 0 {
                    out.push(',');
                }
                out.push_str(r#"{"tag":"#);
                push_json_str(&mut out, &axis.tag);
                out.push_str(r#","name":"#);
                push_json_str(&mut out, &axis.name);
                let _ = write!(
                    out,
                    r#","min":{},"default":{},"max":{},"hidden":{}}}"#,
                    fmt_json_f32(axis.min),
                    fmt_json_f32(axis.default),
                    fmt_json_f32(axis.max),
                    axis.hidden
                );
            }
            out.push_str(r#"],"namedInstances":["#);
            for (ni, inst) in face.named_instances.iter().enumerate() {
                if ni > 0 {
                    out.push(',');
                }
                out.push_str(r#"{"name":"#);
                push_json_str(&mut out, &inst.name);
                out.push_str(r#","coords":{"#);
                for (ci, (tag, val)) in inst.coords.iter().enumerate() {
                    if ci > 0 {
                        out.push(',');
                    }
                    push_json_str(&mut out, tag);
                    let _ = write!(out, ":{}", fmt_json_f32(*val));
                }
                out.push_str("}}");
            }
            out.push_str("]}");
        }
        out.push_str("]}");
        out
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str(r#"\""#),
            '\\' => out.push_str(r#"\\"#),
            '\n' => out.push_str(r#"\n"#),
            '\r' => out.push_str(r#"\r"#),
            '\t' => out.push_str(r#"\t"#),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn fmt_json_f32(v: f32) -> String {
    if !v.is_finite() {
        return "0".to_string();
    }
    // Emit clean integer formatting when exact (e.g. 400 rather than 400.0), else trimmed float
    if (v - v.round()).abs() < 1e-5 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{:.4}", v);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Inspects a standalone TTF/OTF or TTC/OTC font collection and returns metadata for every face,
/// including family/style names, monospace status, variation axes, and named instances.
pub fn inspect_font(font_data: &[u8]) -> Result<FontCollectionInfo, String> {
    let file_ref =
        FileRef::new(font_data).map_err(|e| format!("failed to parse font container: {}", e))?;

    match file_ref {
        FileRef::Font(font) => Ok(FontCollectionInfo {
            is_collection: false,
            faces: vec![inspect_single_face(&font, 0)],
        }),
        FileRef::Collection(collection) => {
            let count = collection.len();
            if count == 0 {
                return Err("font collection contains no faces".to_string());
            }
            let mut faces = Vec::with_capacity(count as usize);
            for idx in 0..count {
                let font = collection
                    .get(idx)
                    .map_err(|e| format!("failed to parse collection face {}: {}", idx, e))?;
                faces.push(inspect_single_face(&font, idx));
            }
            Ok(FontCollectionInfo {
                is_collection: true,
                faces,
            })
        }
    }
}

fn inspect_single_face(font: &FontRef<'_>, index: u32) -> FontFaceInfo {
    let family = font
        .localized_strings(StringId::TYPOGRAPHIC_FAMILY_NAME)
        .english_or_first()
        .or_else(|| {
            font.localized_strings(StringId::FAMILY_NAME)
                .english_or_first()
        })
        .map(|s| s.to_string())
        .unwrap_or_default();

    let style = font
        .localized_strings(StringId::TYPOGRAPHIC_SUBFAMILY_NAME)
        .english_or_first()
        .or_else(|| {
            font.localized_strings(StringId::SUBFAMILY_NAME)
                .english_or_first()
        })
        .map(|s| s.to_string())
        .unwrap_or_else(|| "Regular".to_string());

    let is_monospace = detect_face_monospace(font, &Location::default());

    let axes_col = font.axes();
    let is_variable = !axes_col.is_empty();
    let mut axes = Vec::with_capacity(axes_col.len());
    for axis in axes_col.iter() {
        let tag = axis.tag().to_string();
        let name = font
            .localized_strings(axis.name_id())
            .english_or_first()
            .map(|s| s.to_string())
            .unwrap_or_else(|| tag.clone());
        axes.push(FontAxisInfo {
            tag,
            name,
            min: axis.min_value(),
            default: axis.default_value(),
            max: axis.max_value(),
            hidden: axis.is_hidden(),
        });
    }

    let mut named_instances = Vec::new();
    for inst in font.named_instances().iter() {
        let name = font
            .localized_strings(inst.subfamily_name_id())
            .english_or_first()
            .map(|s| s.to_string())
            .unwrap_or_default();
        let coords: Vec<(String, f32)> = axes
            .iter()
            .zip(inst.user_coords())
            .map(|(axis, val)| (axis.tag.clone(), val))
            .collect();
        named_instances.push(FontNamedInstanceInfo { name, coords });
    }

    FontFaceInfo {
        index,
        family,
        style,
        is_monospace,
        is_variable,
        axes,
        named_instances,
    }
}

/// Extracts a single face at `face_index` from a TTC/OTC font collection into a standalone,
/// checksum-valid `.ttf` / `.otf` SFNT byte vector (usable directly by browser `FontFace` APIs).
///
/// For a single-face `.ttf`/`.otf` input, returns a copy of `font_data` when `face_index == 0`
/// and an error for any non-zero index.
pub fn extract_font_face(font_data: &[u8], face_index: u32) -> Result<Vec<u8>, String> {
    if font_data.len() < 12 {
        return Err("font data too short".to_string());
    }

    if &font_data[0..4] != b"ttcf" {
        // Validate as standalone SFNT font
        FontRef::from_index(font_data, 0)
            .map_err(|e| format!("failed to parse standalone font: {}", e))?;
        if face_index != 0 {
            return Err(format!(
                "face_index {} out of bounds for single-face font (1 face available)",
                face_index
            ));
        }
        return Ok(font_data.to_vec());
    }

    let num_fonts = read_be_u32(font_data, 8)?;
    if face_index >= num_fonts {
        return Err(format!(
            "face_index {} out of bounds for font collection ({} faces available)",
            face_index, num_fonts
        ));
    }

    let offset_entry_pos = 12usize
        .checked_add((face_index as usize).saturating_mul(4))
        .ok_or_else(|| "TTC offset table overflow".to_string())?;
    let sfnt_offset = read_be_u32(font_data, offset_entry_pos)? as usize;

    let sfnt_end = sfnt_offset
        .checked_add(12)
        .ok_or_else(|| "SFNT header offset overflow".to_string())?;
    if sfnt_end > font_data.len() {
        return Err("truncated SFNT header inside TTC".to_string());
    }

    let sfnt_version = &font_data[sfnt_offset..sfnt_offset + 4];
    let num_tables = read_be_u16(font_data, sfnt_offset + 4)? as usize;
    if num_tables == 0 {
        return Err("SFNT face contains no tables".to_string());
    }

    let records_start = sfnt_offset + 12;
    let records_end = records_start
        .checked_add(num_tables * 16)
        .ok_or_else(|| "SFNT table directory overflow".to_string())?;
    if records_end > font_data.len() {
        return Err("truncated SFNT table directory inside TTC".to_string());
    }

    #[derive(Clone, Copy)]
    struct TableEntry {
        tag: [u8; 4],
        checksum: u32,
        src_offset: usize,
        length: usize,
    }

    let mut entries = Vec::with_capacity(num_tables);
    for i in 0..num_tables {
        let rec = records_start + i * 16;
        let tag = [
            font_data[rec],
            font_data[rec + 1],
            font_data[rec + 2],
            font_data[rec + 3],
        ];
        let checksum = read_be_u32(font_data, rec + 4)?;
        let offset = read_be_u32(font_data, rec + 8)? as usize;
        let length = read_be_u32(font_data, rec + 12)? as usize;
        let end = offset
            .checked_add(length)
            .ok_or_else(|| "SFNT table slice overflow".to_string())?;
        if end > font_data.len() {
            return Err(format!(
                "SFNT table '{}' exceeds TTC buffer bounds",
                String::from_utf8_lossy(&tag)
            ));
        }
        entries.push(TableEntry {
            tag,
            checksum,
            src_offset: offset,
            length,
        });
    }

    // OpenType requires table records to be sorted in ascending tag order
    entries.sort_by_key(|e| e.tag);

    let header_len = 12 + num_tables * 16;
    let total_data_len: usize = entries.iter().map(|e| (e.length + 3) & !3).sum();
    let mut out = vec![0u8; header_len + total_data_len];

    // Write SFNT Offset Table with spec-compliant searchRange / entrySelector / rangeShift
    let max_pow2 = largest_power_of_two_leq(num_tables as u16);
    let search_range = max_pow2.saturating_mul(16);
    let entry_selector = max_pow2.trailing_zeros() as u16;
    let range_shift = (num_tables as u16)
        .saturating_mul(16)
        .saturating_sub(search_range);

    out[0..4].copy_from_slice(sfnt_version);
    out[4..6].copy_from_slice(&(num_tables as u16).to_be_bytes());
    out[6..8].copy_from_slice(&search_range.to_be_bytes());
    out[8..10].copy_from_slice(&entry_selector.to_be_bytes());
    out[10..12].copy_from_slice(&range_shift.to_be_bytes());

    let mut cursor = header_len;
    let mut head_info: Option<(usize, usize, usize)> = None; // (record_pos, dst_offset, length)

    for (i, entry) in entries.iter().enumerate() {
        let rec_pos = 12 + i * 16;
        let padded_len = (entry.length + 3) & !3;
        out[cursor..cursor + entry.length]
            .copy_from_slice(&font_data[entry.src_offset..entry.src_offset + entry.length]);

        let mut checksum = entry.checksum;
        if &entry.tag == b"head" && entry.length >= 12 {
            // Zero out head.checkSumAdjustment before computing checksums
            out[cursor + 8..cursor + 12].fill(0);
            checksum = sfnt_checksum(&out[cursor..cursor + padded_len]);
            head_info = Some((rec_pos, cursor, padded_len));
        }

        out[rec_pos..rec_pos + 4].copy_from_slice(&entry.tag);
        out[rec_pos + 4..rec_pos + 8].copy_from_slice(&checksum.to_be_bytes());
        out[rec_pos + 8..rec_pos + 12].copy_from_slice(&(cursor as u32).to_be_bytes());
        out[rec_pos + 12..rec_pos + 16].copy_from_slice(&(entry.length as u32).to_be_bytes());

        cursor += padded_len;
    }

    if let Some((_rec_pos, head_off, _head_padded)) = head_info {
        let full_sum = sfnt_checksum(&out);
        let adjustment = 0xB1B0_AFBAu32.wrapping_sub(full_sum);
        out[head_off + 8..head_off + 12].copy_from_slice(&adjustment.to_be_bytes());
    }

    // Sanity check that the repacked font parses cleanly
    FontRef::from_index(&out, 0)
        .map_err(|e| format!("extracted SFNT face failed validation: {}", e))?;

    Ok(out)
}

fn read_be_u16(data: &[u8], offset: usize) -> Result<u16, String> {
    let slice = data
        .get(offset..offset + 2)
        .ok_or_else(|| "unexpected EOF reading u16".to_string())?;
    Ok(u16::from_be_bytes([slice[0], slice[1]]))
}

fn read_be_u32(data: &[u8], offset: usize) -> Result<u32, String> {
    let slice = data
        .get(offset..offset + 4)
        .ok_or_else(|| "unexpected EOF reading u32".to_string())?;
    Ok(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn largest_power_of_two_leq(n: u16) -> u16 {
    if n == 0 {
        return 0;
    }
    1u16 << (15 - n.leading_zeros())
}

fn sfnt_checksum(data: &[u8]) -> u32 {
    let mut sum = 0u32;
    let (chunks, rem) = data.as_chunks::<4>();
    for c in chunks {
        sum = sum.wrapping_add(u32::from_be_bytes(*c));
    }
    if !rem.is_empty() {
        let mut tail = [0u8; 4];
        tail[..rem.len()].copy_from_slice(rem);
        sum = sum.wrapping_add(u32::from_be_bytes(tail));
    }
    sum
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

struct ZenoOutlinePen<'a> {
    commands: &'a mut Vec<Command>,
    baseline_y: f32,
}

impl OutlinePen for ZenoOutlinePen<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.commands
            .push(Command::MoveTo(Vector::new(x, self.baseline_y - y)));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.commands
            .push(Command::LineTo(Vector::new(x, self.baseline_y - y)));
    }

    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        self.commands.push(Command::QuadTo(
            Vector::new(cx0, self.baseline_y - cy0),
            Vector::new(x, self.baseline_y - y),
        ));
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        self.commands.push(Command::CurveTo(
            Vector::new(cx0, self.baseline_y - cy0),
            Vector::new(cx1, self.baseline_y - cy1),
            Vector::new(x, self.baseline_y - y),
        ));
    }

    fn close(&mut self) {
        self.commands.push(Command::Close);
    }
}

fn detect_face_monospace(font: &FontRef<'_>, location: &Location) -> bool {
    let charmap = font.charmap();
    let gm = font.glyph_metrics(Size::new(12.0), location);
    if let (Some(gid_i), Some(gid_w)) = (charmap.map('i'), charmap.map('W')) {
        if let (Some(adv_i), Some(adv_w)) = (gm.advance_width(gid_i), gm.advance_width(gid_w)) {
            return (adv_i - adv_w).abs() < 1e-3;
        }
    }
    font.post()
        .map(|p| p.is_fixed_pitch() != 0)
        .unwrap_or(false)
}

/// Manages a parsed TrueType/OpenType font face (including TTC/OTC collections and Variable
/// Fonts) and rasterizes glyphs via `skrifa` + `zeno`.
pub struct FontManager {
    font_data: Arc<[u8]>,
    face_index: u32,
    location: Location,
    canonical_variations: Vec<([u8; 4], u32)>,
}

impl FontManager {
    /// Loads face `0` with default variation coordinates from raw font bytes.
    pub fn new(font_data: &[u8]) -> Result<Self, String> {
        Self::from_arc(Arc::from(font_data), &FontLoadOptions::default())
    }

    /// Loads a specific face and optional variation coordinates from raw font bytes.
    pub fn with_options(font_data: &[u8], options: &FontLoadOptions) -> Result<Self, String> {
        Self::from_arc(Arc::from(font_data), options)
    }

    /// Loads a specific face and optional variation coordinates from a shared `Arc<[u8]>`.
    pub fn from_arc(font_data: Arc<[u8]>, options: &FontLoadOptions) -> Result<Self, String> {
        // Validate container & bounds clearly
        let file_ref = FileRef::new(&font_data)
            .map_err(|e| format!("failed to parse font container: {}", e))?;
        match file_ref {
            FileRef::Font(_) => {
                if options.face_index != 0 {
                    return Err(format!(
                        "face_index {} out of bounds for single-face font (1 face available)",
                        options.face_index
                    ));
                }
            }
            FileRef::Collection(col) => {
                let count = col.len();
                if options.face_index >= count {
                    return Err(format!(
                        "face_index {} out of bounds for font collection ({} faces available)",
                        options.face_index, count
                    ));
                }
            }
        }

        let font = FontRef::from_index(&font_data, options.face_index)
            .map_err(|e| format!("failed to load face {}: {}", options.face_index, e))?;

        let (location, canonical_variations) = resolve_variations(&font, &options.variations);

        Ok(Self {
            font_data,
            face_index: options.face_index,
            location,
            canonical_variations,
        })
    }

    pub fn face_index(&self) -> u32 {
        self.face_index
    }

    /// Returns canonicalized `(tag, value_bits)` pairs reflecting the active clamped variations
    /// for this face (empty on static fonts or when all axes are at their defaults).
    pub fn canonical_variations(&self) -> &[([u8; 4], u32)] {
        &self.canonical_variations
    }

    /// Updates active OpenType variation coordinates in-place without reloading font bytes.
    /// Unknown axes are silently ignored and out-of-range values are clamped to `[min, max]`.
    pub fn set_variations(&mut self, variations: &[FontVariation]) -> Result<(), String> {
        let font = self.font_ref()?;
        let (location, canonical_variations) = resolve_variations(&font, variations);
        self.location = location;
        self.canonical_variations = canonical_variations;
        Ok(())
    }

    fn font_ref(&self) -> Result<FontRef<'_>, String> {
        FontRef::from_index(&self.font_data, self.face_index)
            .map_err(|e| format!("failed to access font face {}: {}", self.face_index, e))
    }

    /// Checks if the active font face & variation instance is functionally monospaced.
    pub fn is_monospace(&self) -> bool {
        match self.font_ref() {
            Ok(font) => detect_face_monospace(&font, &self.location),
            Err(_) => false,
        }
    }

    /// Resolves integer `cell_height`, exact floating-point `exact_line_height_px`, and
    /// `baseline_y` in pixels for the given pixel font size, `LineHeightMode`, and optional
    /// explicit host `line_height_px` override.
    pub fn resolve_line_metrics_exact(
        &self,
        px: f32,
        mode: LineHeightMode,
        line_height_px: Option<f32>,
    ) -> Result<ResolvedLineMetrics, String> {
        if !px.is_finite() || px <= 0.0 {
            return Err(format!("Invalid pixel font size: {}", px));
        }
        let font = self.font_ref()?;
        let upem = font
            .head()
            .map(|h| h.units_per_em())
            .map_err(|e| format!("failed to read font head table: {}", e))?;
        if upem == 0 {
            return Err("font units_per_em is zero".to_string());
        }
        let scale = px / upem as f32;
        let coords = self.location.coords();

        let hhea = font
            .selected_hhea()
            .map_err(|e| format!("failed to retrieve hhea table from font: {}", e))?;
        let hhea_tuple = (
            hhea.ascender().to_i16() as f32 * scale,
            hhea.descender().to_i16() as f32 * scale,
            hhea.line_gap().to_i16() as f32 * scale,
        );

        let os2 = font.os2().ok();
        let use_typo = os2
            .as_ref()
            .is_some_and(|t| t.fs_selection().contains(SelectionFlags::USE_TYPO_METRICS));

        let os2_typo = os2.as_ref().and_then(|t| {
            let asc = t.s_typo_ascender();
            let desc = t.s_typo_descender();
            if (asc as i32 - desc as i32) <= 0 {
                return None;
            }
            Some((
                asc as f32 * scale,
                desc as f32 * scale,
                t.s_typo_line_gap() as f32 * scale,
            ))
        });

        let os2_win = os2.as_ref().and_then(|t| {
            let asc = t.us_win_ascent() as i32;
            let desc = -(t.us_win_descent() as i32);
            if (asc - desc) <= 0 {
                return None;
            }
            Some((asc as f32 * scale, desc as f32 * scale, 0.0))
        });

        let (mut ascent, mut descent, mut line_gap, apply_mvar) = match mode {
            LineHeightMode::Hhea => (hhea_tuple.0, hhea_tuple.1, hhea_tuple.2, true),
            LineHeightMode::Typo => {
                if use_typo {
                    let (a, d, g) = os2_typo.unwrap_or(hhea_tuple);
                    (a, d, g, true)
                } else {
                    (hhea_tuple.0, hhea_tuple.1, hhea_tuple.2, true)
                }
            }
            LineHeightMode::Win => {
                if use_typo {
                    let (a, d, g) = os2_typo.unwrap_or(hhea_tuple);
                    (a, d, g, true)
                } else if let Some((a, d, g)) = os2_win {
                    (a, d, g, false)
                } else {
                    (hhea_tuple.0, hhea_tuple.1, hhea_tuple.2, true)
                }
            }
        };

        // Apply OpenType MVAR vertical metric deltas on variable font instances
        if apply_mvar && !coords.is_empty() {
            if let Ok(mvar) = font.mvar() {
                let delta = |tag| {
                    mvar.metric_delta(tag, coords)
                        .unwrap_or_default()
                        .to_f64() as f32
                        * scale
                };
                ascent += delta(HASC);
                descent += delta(HDSC);
                line_gap += delta(HLGP);
            }
        }

        // Normalize sign convention: ascent >= 0, descent <= 0
        ascent = ascent.abs();
        descent = -descent.abs();

        if let Some(custom_lh) = line_height_px {
            if !custom_lh.is_finite() || custom_lh <= 0.0 {
                return Err(format!("Invalid line_height_px: {}", custom_lh));
            }
            let exact_line_height_px = custom_lh.max(1.0);
            let cell_height = exact_line_height_px.round() as usize;
            let baseline_y = ascent + (cell_height as f32 - (ascent - descent)) * 0.5;
            return Ok(ResolvedLineMetrics {
                cell_height,
                exact_line_height_px,
                baseline_y,
            });
        }

        // Using round() instead of ceil() matches the layout engines of Figma/Blink for raster cells
        let exact_line_height_px = (ascent - descent + line_gap).max(1.0);
        let cell_height = exact_line_height_px.round() as usize;
        let baseline_y = ascent + (line_gap * 0.5);
        Ok(ResolvedLineMetrics {
            cell_height,
            exact_line_height_px,
            baseline_y,
        })
    }

    /// Resolves `(cell_height, baseline_y)` in pixels for the given pixel font size,
    /// `LineHeightMode`, and optional explicit host `line_height_px` override.
    pub fn resolve_line_metrics(
        &self,
        px: f32,
        mode: LineHeightMode,
        line_height_px: Option<f32>,
    ) -> Result<(usize, f32), String> {
        let m = self.resolve_line_metrics_exact(px, mode, line_height_px)?;
        Ok((m.cell_height, m.baseline_y))
    }

    /// Rasterizes all non-control, non-PUA, non-zero-width Unicode characters in the font face.
    pub fn rasterize_all_chars(
        &self,
        font_size: f32,
        dpi: f32,
    ) -> Result<Vec<RasterizedGlyph>, String> {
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
    /// `line_height_px` override, honoring the active `face_index` and variation coordinates.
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

        let font = self.font_ref()?;
        let charmap = font.charmap();
        let whitelist_set: Option<HashSet<char>> = whitelist.map(|s| s.chars().collect());
        let blacklist_set: Option<HashSet<char>> = blacklist.map(|s| s.chars().collect());

        // Collect & sort deterministically so iteration order never depends on HashMap randomization
        let mut char_gids: Vec<(char, skrifa::GlyphId)> = Vec::new();
        if let Some(ref ws) = whitelist_set {
            for &c in ws {
                if !is_valid_unicode_char(c) {
                    continue;
                }
                if blacklist_set.as_ref().is_some_and(|bs| bs.contains(&c)) {
                    continue;
                }
                if let Some(gid) = charmap.map(c) {
                    char_gids.push((c, gid));
                }
            }
        } else {
            for (cp, gid) in charmap.mappings() {
                let Some(c) = char::from_u32(cp) else {
                    continue;
                };
                if !is_valid_unicode_char(c) {
                    continue;
                }
                if blacklist_set.as_ref().is_some_and(|bs| bs.contains(&c)) {
                    continue;
                }
                char_gids.push((c, gid));
            }
        }
        char_gids.sort_unstable_by_key(|&(c, _)| c);
        char_gids.dedup_by_key(|&mut (c, _)| c);

        let size = Size::new(px);
        let glyph_metrics = font.glyph_metrics(size, &self.location);
        let outlines = font.outline_glyphs();

        let mut scratch = Scratch::new();
        let mut commands: Vec<Command> = Vec::with_capacity(64);
        let mut glyphs = Vec::with_capacity(char_gids.len());

        for (c, gid) in char_gids {
            let advance_width = match glyph_metrics.advance_width(gid) {
                Some(adv) if adv.is_finite() && adv > 0.0 => adv,
                _ => continue,
            };
            let cell_width = advance_width.ceil() as usize;
            if cell_width == 0 {
                continue;
            }

            let mut full_cell = vec![0u8; cell_width * cell_height];
            if let Some(outline) = outlines.get(gid) {
                commands.clear();
                let mut pen = ZenoOutlinePen {
                    commands: &mut commands,
                    baseline_y,
                };
                let settings = DrawSettings::unhinted(size, &self.location);
                if outline.draw(settings, &mut pen).is_ok() && !commands.is_empty() {
                    Mask::with_scratch(&commands, &mut scratch)
                        .format(Format::Alpha)
                        .origin(Origin::TopLeft)
                        .size(cell_width as u32, cell_height as u32)
                        .render_into(&mut full_cell, None);
                }
            }

            glyphs.push(RasterizedGlyph {
                character: c,
                width: cell_width,
                height: cell_height,
                advance_width,
                bitmap: full_cell,
            });
        }

        Ok(glyphs)
    }
}

fn is_valid_unicode_char(c: char) -> bool {
    let u = c as u32;
    !c.is_control()
        && !(0xE000..=0xF8FF).contains(&u) // Private Use Area (PUA)
        && !(0xF0000..=0xFFFFD).contains(&u) // PUA Plane 15
        && !(0x100000..=0x10FFFD).contains(&u) // PUA Plane 16
}

fn resolve_variations(
    font: &FontRef<'_>,
    variations: &[FontVariation],
) -> (Location, Vec<([u8; 4], u32)>) {
    let axes = font.axes();
    if axes.is_empty() || variations.is_empty() {
        return (Location::default(), Vec::new());
    }

    let settings: Vec<(Tag, f32)> = variations
        .iter()
        .filter(|v| v.value.is_finite())
        .map(|v| (Tag::new(&v.tag), v.value))
        .collect();

    let location = axes.location(settings.iter().copied());
    let mut canonical: Vec<([u8; 4], u32)> = axes
        .filter(settings)
        .map(|s| {
            let val = if s.value == 0.0 { 0.0f32 } else { s.value };
            (s.selector.to_be_bytes(), val.to_bits())
        })
        .collect();
    canonical.sort_unstable_by_key(|&(tag, _)| tag);
    (location, canonical)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::path::PathBuf;

    fn load_bundled_font(name: &str) -> Vec<u8> {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../web/fonts")
            .join(name);
        std::fs::read(&p).unwrap_or_else(|e| panic!("bundled {} should exist: {}", name, e))
    }

    /// Builds a valid TTC v1 binary wrapping multiple standalone SFNT `.ttf`/`.otf` fonts.
    pub(crate) fn build_synthetic_ttc(faces: &[&[u8]]) -> Vec<u8> {
        let num_fonts = faces.len() as u32;
        let header_size = 12 + faces.len() * 4;
        let mut out = vec![0u8; header_size];
        out[0..4].copy_from_slice(b"ttcf");
        out[4..6].copy_from_slice(&1u16.to_be_bytes()); // majorVersion = 1
        out[6..8].copy_from_slice(&0u16.to_be_bytes()); // minorVersion = 0
        out[8..12].copy_from_slice(&num_fonts.to_be_bytes());

        for (i, face) in faces.iter().enumerate() {
            // Align each embedded SFNT to 4 bytes
            while !out.len().is_multiple_of(4) {
                out.push(0);
            }
            let base = out.len() as u32;
            let off_pos = 12 + i * 4;
            out[off_pos..off_pos + 4].copy_from_slice(&base.to_be_bytes());

            // Copy SFNT bytes and rebase each table record's offset by `base`
            let start = out.len();
            out.extend_from_slice(face);
            let num_tables = u16::from_be_bytes([face[4], face[5]]) as usize;
            for t in 0..num_tables {
                let rec = start + 12 + t * 16;
                let orig_off = u32::from_be_bytes([
                    out[rec + 8],
                    out[rec + 9],
                    out[rec + 10],
                    out[rec + 11],
                ]);
                let rebased = orig_off + base;
                out[rec + 8..rec + 12].copy_from_slice(&rebased.to_be_bytes());
            }
        }
        out
    }

    #[test]
    fn parses_variation_strings() {
        assert!(parse_variations("").unwrap().is_empty());
        let parsed = parse_variations(" wght = 700 , wdth=87.5 ").unwrap();
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].tag, *b"wght");
        assert_eq!(parsed[0].value, 700.0);
        assert_eq!(parsed[1].tag, *b"wdth");
        assert_eq!(parsed[1].value, 87.5);
        assert!(parse_variations("bad").is_err());
        assert!(parse_variations("wg=700").is_err());
        assert!(parse_variations("wght=abc").is_err());
    }

    #[test]
    fn resolve_line_metrics_supports_hhea_typo_and_custom_override() {
        let bytes = load_bundled_font("Inter-Regular.ttf");
        let mgr = FontManager::new(&bytes).unwrap();

        let (h_hhea, b_hhea) = mgr
            .resolve_line_metrics(12.0, LineHeightMode::Hhea, None)
            .unwrap();
        let (h_typo, _b_typo) = mgr
            .resolve_line_metrics(12.0, LineHeightMode::Typo, None)
            .unwrap();
        // Inter has matching hhea & OS/2 sTypo metrics (~14.52px -> 15)
        assert_eq!(h_hhea, 15);
        assert_eq!(h_typo, 15);
        assert!(b_hhea > 0.0 && b_hhea < h_hhea as f32);

        let exact_hhea = mgr
            .resolve_line_metrics_exact(12.0, LineHeightMode::Hhea, None)
            .unwrap();
        assert_eq!(exact_hhea.cell_height, 15);
        assert!((exact_hhea.exact_line_height_px - 14.52).abs() < 0.05);

        let exact_frac = mgr
            .resolve_line_metrics_exact(12.0, LineHeightMode::Hhea, Some(14.5))
            .unwrap();
        assert_eq!(exact_frac.cell_height, 15);
        assert!((exact_frac.exact_line_height_px - 14.5).abs() < 1e-5);

        // Explicit host line_height_px overrides cell_height and shifts baseline symmetrically
        let (h_tight, b_tight) = mgr
            .resolve_line_metrics(12.0, LineHeightMode::Hhea, Some(12.0))
            .unwrap();
        let (h_loose, b_loose) = mgr
            .resolve_line_metrics(12.0, LineHeightMode::Hhea, Some(22.0))
            .unwrap();
        assert_eq!(h_tight, 12);
        assert_eq!(h_loose, 22);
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
        let bytes = load_bundled_font("IBMPlexSerif-Regular.ttf");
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

    #[test]
    fn ttc_collection_inspection_face_selection_and_extraction_roundtrip() {
        let inter = load_bundled_font("Inter-Regular.ttf");
        let jb = load_bundled_font("JetBrainsMono-Regular.ttf");
        let ttc = build_synthetic_ttc(&[&inter, &jb]);

        let info = inspect_font(&ttc).unwrap();
        assert!(info.is_collection);
        assert_eq!(info.faces.len(), 2);
        assert_eq!(info.faces[0].index, 0);
        assert!(!info.faces[0].is_monospace);
        assert_eq!(info.faces[1].index, 1);
        assert!(info.faces[1].is_monospace);

        let json = info.to_json();
        assert!(json.contains(r#""isCollection":true"#));
        assert!(json.contains("JetBrains Mono"));

        // Loading face 0 vs face 1 selects distinct metrics and monospace status
        let m0 = FontManager::with_options(
            &ttc,
            &FontLoadOptions {
                face_index: 0,
                variations: vec![],
            },
        )
        .unwrap();
        let m1 = FontManager::with_options(
            &ttc,
            &FontLoadOptions {
                face_index: 1,
                variations: vec![],
            },
        )
        .unwrap();
        assert!(!m0.is_monospace());
        assert!(m1.is_monospace());

        // Out-of-bounds face_index returns clear error
        assert!(FontManager::with_options(
            &ttc,
            &FontLoadOptions {
                face_index: 2,
                variations: vec![],
            }
        )
        .is_err());

        // Extracting face 1 yields a valid standalone single-face TTF
        let extracted = extract_font_face(&ttc, 1).unwrap();
        assert_ne!(&extracted[0..4], b"ttcf");
        let extracted_info = inspect_font(&extracted).unwrap();
        assert!(!extracted_info.is_collection);
        assert_eq!(extracted_info.faces.len(), 1);
        assert!(extracted_info.faces[0].is_monospace);

        let m_ext = FontManager::new(&extracted).unwrap();
        assert!(m_ext.is_monospace());
        let g_ttc = m1
            .rasterize_filtered(12.0, 96.0, Some("A@ "), None)
            .unwrap();
        let g_ext = m_ext
            .rasterize_filtered(12.0, 96.0, Some("A@ "), None)
            .unwrap();
        assert_eq!(g_ttc.len(), g_ext.len());
        assert_eq!(g_ttc[0].bitmap, g_ext[0].bitmap);
    }

    #[test]
    fn variable_font_weight_changes_ink_density_and_advance_width() {
        // Test against a real variable font when available on the host (e.g. Windows Bahnschrift / Cascadia)
        let candidates = [
            "C:\\Windows\\Fonts\\bahnschrift.ttf",
            "C:\\Windows\\Fonts\\CascadiaMono.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Variable.ttf",
        ];
        let Some(bytes) = candidates.iter().find_map(|p| std::fs::read(p).ok()) else {
            return;
        };

        let info = inspect_font(&bytes).unwrap();
        assert!(info.faces[0].is_variable);
        assert!(info.faces[0].axes.iter().any(|a| a.tag == "wght"));

        let mut mgr = FontManager::with_options(
            &bytes,
            &FontLoadOptions {
                face_index: 0,
                variations: vec![FontVariation::new(*b"wght", 300.0)],
            },
        )
        .unwrap();
        let light_glyphs = mgr
            .rasterize_filtered(16.0, 96.0, Some("HMW"), None)
            .unwrap();

        mgr.set_variations(&[FontVariation::new(*b"wght", 700.0)])
            .unwrap();
        let bold_glyphs = mgr
            .rasterize_filtered(16.0, 96.0, Some("HMW"), None)
            .unwrap();

        let ink_sum = |glyphs: &[RasterizedGlyph]| -> u64 {
            glyphs
                .iter()
                .flat_map(|g| g.bitmap.iter())
                .map(|&v| v as u64)
                .sum()
        };
        let light_ink = ink_sum(&light_glyphs);
        let bold_ink = ink_sum(&bold_glyphs);
        assert!(
            bold_ink > light_ink,
            "expected wght=700 ink ({}) > wght=300 ink ({})",
            bold_ink,
            light_ink
        );

        // If the font also exposes a `wdth` axis (e.g. Bahnschrift), verify HVAR advance_width
        if let Some(wdth_axis) = info.faces[0].axes.iter().find(|a| a.tag == "wdth") {
            mgr.set_variations(&[FontVariation::new(*b"wdth", wdth_axis.min)])
                .unwrap();
            let narrow = mgr.rasterize_filtered(16.0, 96.0, Some("H"), None).unwrap();
            mgr.set_variations(&[FontVariation::new(*b"wdth", wdth_axis.max)])
                .unwrap();
            let wide = mgr.rasterize_filtered(16.0, 96.0, Some("H"), None).unwrap();
            assert!(
                wide[0].advance_width > narrow[0].advance_width,
                "expected HVAR advance_width at wdth={} ({}) > wdth={} ({})",
                wdth_axis.max,
                wide[0].advance_width,
                wdth_axis.min,
                narrow[0].advance_width
            );
        }
    }
}
