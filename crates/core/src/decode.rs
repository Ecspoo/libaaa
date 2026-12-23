use image::io::Reader as ImageReader;
use image::DynamicImage;
use std::io::Cursor;
use std::path::Path;

/// Decodes an image from raw bytes using content-based magic-byte format detection
/// and automatically applies EXIF Orientation correction (JPEG / WebP / TIFF) if present.
pub fn decode_image_bytes(bytes: &[u8]) -> Result<DynamicImage, String> {
    let reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| format!("failed to detect image format: {}", e))?;
    let img = reader
        .decode()
        .map_err(|e| format!("failed to decode image: {}", e))?;
    Ok(apply_exif_orientation(img, extract_exif_orientation(bytes)))
}

/// Reads and decodes an image from disk using content-based magic-byte format detection
/// (ignoring mismatched or missing file extensions) and applies EXIF Orientation correction.
pub fn decode_image_path(path: &Path) -> Result<DynamicImage, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("failed to read '{}': {}", path.display(), e))?;
    decode_image_bytes(&bytes)
}

/// Extracts the EXIF Orientation tag (`1..=8`) from JPEG APP1, WebP `EXIF` chunk, or raw TIFF bytes.
pub fn extract_exif_orientation(bytes: &[u8]) -> Option<u16> {
    if bytes.len() < 4 {
        return None;
    }
    if bytes.starts_with(&[0xFF, 0xD8]) {
        return extract_jpeg_orientation(bytes);
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return extract_webp_orientation(bytes);
    }
    if bytes.starts_with(b"II\x2A\x00") || bytes.starts_with(b"MM\x00\x2A") {
        return parse_tiff_orientation(bytes);
    }
    None
}

/// Transforms `img` according to the EXIF Orientation tag (`1..=8`).
pub fn apply_exif_orientation(img: DynamicImage, orientation: Option<u16>) -> DynamicImage {
    match orientation {
        Some(2) => img.fliph(),
        Some(3) => img.rotate180(),
        Some(4) => img.flipv(),
        Some(5) => img.rotate90().fliph(),
        Some(6) => img.rotate90(),
        Some(7) => img.rotate90().flipv(),
        Some(8) => img.rotate270(),
        _ => img,
    }
}

fn extract_jpeg_orientation(bytes: &[u8]) -> Option<u16> {
    let mut pos = 2usize;
    while pos < bytes.len() {
        // Locate marker prefix 0xFF
        if bytes[pos] != 0xFF {
            return None;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            return None;
        }
        let marker = bytes[pos];
        pos += 1;

        // Start of Scan (0xDA) or End of Image (0xD9) terminates metadata segments
        if marker == 0xDA || marker == 0xD9 {
            return None;
        }
        // Standalone markers without payload length (RST0..RST7, TEM, SOI)
        if marker == 0x01 || (0xD0..=0xD8).contains(&marker) {
            continue;
        }

        if pos + 2 > bytes.len() {
            return None;
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        pos += 2;
        if seg_len < 2 {
            return None;
        }
        let payload_len = seg_len - 2;
        let end = pos.checked_add(payload_len)?;
        if end > bytes.len() {
            return None;
        }

        if marker == 0xE1 {
            let payload = &bytes[pos..end];
            if let Some(tiff) = payload.strip_prefix(b"Exif\0\0") {
                if let Some(ori) = parse_tiff_orientation(tiff) {
                    return Some(ori);
                }
            }
        }
        pos = end;
    }
    None
}

fn extract_webp_orientation(bytes: &[u8]) -> Option<u16> {
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let fourcc = &bytes[pos..pos + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.checked_add(chunk_len)?;
        if payload_end > bytes.len() {
            return None;
        }
        if fourcc == b"EXIF" {
            let payload = &bytes[payload_start..payload_end];
            let tiff = payload.strip_prefix(b"Exif\0\0").unwrap_or(payload);
            if let Some(ori) = parse_tiff_orientation(tiff) {
                return Some(ori);
            }
        }
        let padded = chunk_len.checked_add(chunk_len & 1)?;
        pos = payload_start.checked_add(padded)?;
    }
    None
}

fn parse_tiff_orientation(tiff: &[u8]) -> Option<u16> {
    if tiff.len() < 8 {
        return None;
    }
    let little = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    if read_u16(tiff, 2, little)? != 42 {
        return None;
    }
    let ifd0 = read_u32(tiff, 4, little)? as usize;
    let num_entries = (read_u16(tiff, ifd0, little)? as usize).min(512);

    for i in 0..num_entries {
        let off = ifd0.checked_add(2)?.checked_add(i.checked_mul(12)?)?;
        if off + 12 > tiff.len() {
            break;
        }
        let tag = read_u16(tiff, off, little)?;
        if tag == 0x0112 {
            let field_type = read_u16(tiff, off + 2, little)?;
            let count = read_u32(tiff, off + 4, little)?;
            // Type 3 = SHORT (u16), inline value at bytes 8..10
            if field_type == 3 && count == 1 {
                let val = read_u16(tiff, off + 8, little)?;
                if (1..=8).contains(&val) {
                    return Some(val);
                }
            }
        }
    }
    None
}

fn read_u16(buf: &[u8], off: usize, little: bool) -> Option<u16> {
    let slice = buf.get(off..off + 2)?;
    Some(if little {
        u16::from_le_bytes([slice[0], slice[1]])
    } else {
        u16::from_be_bytes([slice[0], slice[1]])
    })
}

fn read_u32(buf: &[u8], off: usize, little: bool) -> Option<u32> {
    let slice = buf.get(off..off + 4)?;
    Some(if little {
        u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
    } else {
        u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]])
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{ImageBuffer, ImageFormat, Rgb};

    fn build_tiff_exif(orientation: u16, little: bool) -> Vec<u8> {
        let mut out = Vec::new();
        let push_u16 = |buf: &mut Vec<u8>, v: u16| {
            if little {
                buf.extend_from_slice(&v.to_le_bytes());
            } else {
                buf.extend_from_slice(&v.to_be_bytes());
            }
        };
        let push_u32 = |buf: &mut Vec<u8>, v: u32| {
            if little {
                buf.extend_from_slice(&v.to_le_bytes());
            } else {
                buf.extend_from_slice(&v.to_be_bytes());
            }
        };

        out.extend_from_slice(if little { b"II" } else { b"MM" });
        push_u16(&mut out, 42);
        push_u32(&mut out, 8); // IFD0 offset
        push_u16(&mut out, 1); // 1 entry
        push_u16(&mut out, 0x0112); // Orientation tag
        push_u16(&mut out, 3); // SHORT
        push_u32(&mut out, 1); // count = 1
        push_u16(&mut out, orientation);
        push_u16(&mut out, 0); // padding
        push_u32(&mut out, 0); // next IFD
        out
    }

    fn inject_jpeg_exif(jpeg: &[u8], orientation: u16, little: bool) -> Vec<u8> {
        assert!(jpeg.starts_with(&[0xFF, 0xD8]));
        let tiff = build_tiff_exif(orientation, little);
        let mut payload = b"Exif\0\0".to_vec();
        payload.extend_from_slice(&tiff);
        let seg_len = (payload.len() + 2) as u16;

        let mut out = Vec::with_capacity(jpeg.len() + payload.len() + 4);
        out.extend_from_slice(&jpeg[0..2]); // SOI
        out.extend_from_slice(&[0xFF, 0xE1]); // APP1
        out.extend_from_slice(&seg_len.to_be_bytes());
        out.extend_from_slice(&payload);
        out.extend_from_slice(&jpeg[2..]);
        out
    }

    #[test]
    fn decodes_jpeg_and_applies_exif_orientation() {
        // 16x8 asymmetric image aligned to JPEG 8x8 MCU blocks: left 8x8 is white, right 8x8 is black
        let mut img = ImageBuffer::from_pixel(16, 8, Rgb([0u8, 0, 0]));
        for y in 0..8 {
            for x in 0..8 {
                img.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        let mut jpeg = Vec::new();
        DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut jpeg), ImageFormat::Jpeg)
            .unwrap();

        // Orientation 6 (90° CW): 16x8 -> 8x16, old left 8x8 moves to top 8x8
        let jpeg_ori6 = inject_jpeg_exif(&jpeg, 6, true);
        assert_eq!(extract_exif_orientation(&jpeg_ori6), Some(6));
        let decoded = decode_image_bytes(&jpeg_ori6).unwrap();
        assert_eq!(decoded.width(), 8);
        assert_eq!(decoded.height(), 16);
        let rgb = decoded.to_rgb8();
        assert!(rgb.get_pixel(4, 2)[0] > 200);
        assert!(rgb.get_pixel(4, 12)[0] < 50);

        // Big-endian Orientation 8 (270° CW): 16x8 -> 8x16, old left 8x8 moves to bottom 8x8
        let jpeg_ori8 = inject_jpeg_exif(&jpeg, 8, false);
        assert_eq!(extract_exif_orientation(&jpeg_ori8), Some(8));
        let decoded8 = decode_image_bytes(&jpeg_ori8).unwrap();
        assert_eq!(decoded8.width(), 8);
        assert_eq!(decoded8.height(), 16);
        let rgb8 = decoded8.to_rgb8();
        assert!(rgb8.get_pixel(4, 12)[0] > 200);
        assert!(rgb8.get_pixel(4, 2)[0] < 50);
    }

    #[test]
    fn orientation_5_and_7_transpose_and_transverse_correctly() {
        let mut buf = ImageBuffer::from_pixel(3, 2, Rgb([0u8, 0, 0]));
        buf.put_pixel(2, 0, Rgb([255, 0, 0])); // top-right in 3x2
        let img = DynamicImage::ImageRgb8(buf);

        // Orientation 5 (transpose: (x, y) -> (y, x)): (2, 0) -> (0, 2) in 2x3
        let t5 = apply_exif_orientation(img.clone(), Some(5)).to_rgb8();
        assert_eq!(t5.dimensions(), (2, 3));
        assert_eq!(t5.get_pixel(0, 2).0, [255, 0, 0]);

        // Orientation 7 (transverse: (x, y) -> (H-1-y, W-1-x)): (2, 0) -> (1, 0) in 2x3
        let t7 = apply_exif_orientation(img, Some(7)).to_rgb8();
        assert_eq!(t7.dimensions(), (2, 3));
        assert_eq!(t7.get_pixel(1, 0).0, [255, 0, 0]);
    }

    #[test]
    fn extracts_orientation_from_webp_exif_chunk() {
        let tiff = build_tiff_exif(3, true);
        let chunk_len = tiff.len() as u32;
        let riff_size = 4 + 8 + chunk_len + (chunk_len & 1);
        let mut webp = Vec::new();
        webp.extend_from_slice(b"RIFF");
        webp.extend_from_slice(&riff_size.to_le_bytes());
        webp.extend_from_slice(b"WEBP");
        webp.extend_from_slice(b"EXIF");
        webp.extend_from_slice(&chunk_len.to_le_bytes());
        webp.extend_from_slice(&tiff);
        if chunk_len & 1 == 1 {
            webp.push(0);
        }
        assert_eq!(extract_exif_orientation(&webp), Some(3));
    }

    #[test]
    fn decodes_file_with_mismatched_extension_via_magic_bytes() {
        let img = ImageBuffer::from_pixel(4, 4, Rgb([100u8, 150, 200]));
        let mut png_bytes = Vec::new();
        DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut png_bytes), ImageFormat::Png)
            .unwrap();

        let tmp = std::env::temp_dir().join("libaaa_test_png_named_as_jpg.jpg");
        std::fs::write(&tmp, &png_bytes).unwrap();
        let decoded = decode_image_path(&tmp);
        let _ = std::fs::remove_file(&tmp);

        let decoded = decoded.expect("PNG bytes with .jpg extension should decode via magic bytes");
        assert_eq!(decoded.width(), 4);
        assert_eq!(decoded.height(), 4);
    }
}
