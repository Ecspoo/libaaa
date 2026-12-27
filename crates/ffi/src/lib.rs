use libaaa_core::color::ColorMode;
use libaaa_core::engine::{Engine, EngineRenderConfig};
use libaaa_core::font::{
    extract_font_face as core_extract_font_face, inspect_font as core_inspect_font,
    parse_variations, FontLoadOptions, LineHeightMode,
};
use libaaa_core::generator::{LayoutMode, RenderOptions};
use libaaa_core::shaping::DEFAULT_KERN_THRESHOLD_PX;
use std::cell::RefCell;
use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::panic::{catch_unwind, AssertUnwindSafe};

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(msg: impl AsRef<str>) {
    let sanitized = msg.as_ref().replace('\0', " ");
    let c_msg = CString::new(sanitized).ok();
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = c_msg;
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

/// C-ABI layout mode selector (`0 = Mono`, `1 = Proportional`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibaaaLayoutMode {
    Mono = 0,
    Proportional = 1,
}

/// C-ABI color mode selector (`0 = Compensated`, `1 = ConstantValue`, `2 = Original`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibaaaColorMode {
    Compensated = 0,
    ConstantValue = 1,
    Original = 2,
}

/// C-ABI vertical line-height mode selector (`0 = Hhea`, `1 = Typo`, `2 = Win`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LibaaaLineHeightMode {
    Hhea = 0,
    Typo = 1,
    Win = 2,
}

/// Extended rendering options struct for `libaaa_engine_render_ex`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct LibaaaRenderOptions {
    pub cols: u32,
    pub size_pt: f32,
    pub dpi: f32,
    pub top_k: usize,
    pub temp: f32,
    pub color: bool,
    pub color_mode: LibaaaColorMode,
    pub html: bool,
    pub embed_font: bool,
    pub invert: bool,
    pub layout: LibaaaLayoutMode,
    pub gamma: f32,
    pub sharpen: f32,
    pub dither: f32,
    pub repeat_penalty: f32,
    pub kern_threshold: f32,
    pub use_seed: bool,
    pub seed: u64,
    pub preset: *const c_char,
    pub font_name: *const c_char,
    pub line_height_mode: LibaaaLineHeightMode,
    /// Optional explicit line height in pixels (`<= 0.0` uses automatic font metrics).
    pub line_height_px: f32,
    /// Optional custom character whitelist UTF-8 C string (`NULL` or empty uses `preset`;
    /// when non-empty, overrides `preset` and allows Unicode block elements).
    pub whitelist: *const c_char,
}

/// Returns default `LibaaaRenderOptions` suitable for initializing before overriding fields.
#[no_mangle]
pub extern "C" fn libaaa_render_options_default() -> LibaaaRenderOptions {
    LibaaaRenderOptions {
        cols: 80,
        size_pt: 12.0,
        dpi: 96.0,
        top_k: 5,
        temp: 0.1,
        color: false,
        color_mode: LibaaaColorMode::Compensated,
        html: false,
        embed_font: true,
        invert: false,
        layout: LibaaaLayoutMode::Mono,
        gamma: 1.0,
        sharpen: 0.35,
        dither: 0.25,
        repeat_penalty: 0.06,
        kern_threshold: DEFAULT_KERN_THRESHOLD_PX,
        use_seed: false,
        seed: 0,
        preset: std::ptr::null(),
        font_name: std::ptr::null(),
        line_height_mode: LibaaaLineHeightMode::Hhea,
        line_height_px: 0.0,
        whitelist: std::ptr::null(),
    }
}

pub struct NativeEngine {
    engine: Engine,
}

/// Returns a pointer to the last error message on the current thread (valid until the next
/// FFI call on the same thread), or `NULL` if the last call succeeded.
#[no_mangle]
pub extern "C" fn libaaa_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| match slot.borrow().as_ref() {
        Some(c_str) => c_str.as_ptr(),
        None => std::ptr::null(),
    })
}

/// Creates a new NativeEngine instance from raw font bytes (face 0, default variations).
/// The caller is responsible for freeing the engine using `libaaa_engine_free`.
///
/// # Safety
/// `font_data` must either be null or point to a valid readable buffer of at least `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn libaaa_engine_new(font_data: *const u8, len: usize) -> *mut NativeEngine {
    libaaa_engine_new_ex(font_data, len, 0, std::ptr::null())
}

/// Creates a new NativeEngine selecting a specific `face_index` (for TTC/OTC collections) and
/// optional variable-font coordinates C string (e.g. `"wght=700,wdth=100"`, or `NULL` for defaults).
/// The caller is responsible for freeing the engine using `libaaa_engine_free`.
///
/// # Safety
/// `font_data` must either be null or point to a valid readable buffer of at least `len` bytes.
/// `variations` must either be null or a valid null-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn libaaa_engine_new_ex(
    font_data: *const u8,
    len: usize,
    face_index: u32,
    variations: *const c_char,
) -> *mut NativeEngine {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if font_data.is_null() || len == 0 {
            set_last_error("font_data is null or empty");
            return std::ptr::null_mut();
        }
        let var_str = if variations.is_null() {
            ""
        } else {
            match CStr::from_ptr(variations).to_str() {
                Ok(s) => s,
                Err(e) => {
                    set_last_error(format!("invalid UTF-8 in variations: {}", e));
                    return std::ptr::null_mut();
                }
            }
        };
        let parsed_vars = match parse_variations(var_str) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(e);
                return std::ptr::null_mut();
            }
        };
        let font_bytes = std::slice::from_raw_parts(font_data, len);
        let opts = FontLoadOptions {
            face_index,
            variations: parsed_vars,
        };
        match Engine::with_options(font_bytes.to_vec(), opts) {
            Ok(engine) => Box::into_raw(Box::new(NativeEngine { engine })),
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    }));

    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("internal panic in libaaa_engine_new_ex");
            std::ptr::null_mut()
        }
    }
}

/// Updates active variable-font coordinates in-place (e.g. `"wght=700"` or `NULL`/empty for defaults).
/// Returns `true` on success, or `false` on error (inspect `libaaa_last_error()`).
///
/// # Safety
/// `engine` must be a valid mutable `NativeEngine` pointer (not concurrently accessed by another thread),
/// and `variations` must either be null or a valid null-terminated UTF-8 C string.
#[no_mangle]
pub unsafe extern "C" fn libaaa_engine_set_variations(
    engine: *mut NativeEngine,
    variations: *const c_char,
) -> bool {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if engine.is_null() {
            set_last_error("engine pointer is null");
            return false;
        }
        let var_str = if variations.is_null() {
            ""
        } else {
            match CStr::from_ptr(variations).to_str() {
                Ok(s) => s,
                Err(e) => {
                    set_last_error(format!("invalid UTF-8 in variations: {}", e));
                    return false;
                }
            }
        };
        let parsed_vars = match parse_variations(var_str) {
            Ok(v) => v,
            Err(e) => {
                set_last_error(e);
                return false;
            }
        };
        let engine = &mut *engine;
        match engine.engine.set_variations(parsed_vars) {
            Ok(()) => true,
            Err(e) => {
                set_last_error(e);
                false
            }
        }
    }));

    match res {
        Ok(ok) => ok,
        Err(_) => {
            set_last_error("internal panic in libaaa_engine_set_variations");
            false
        }
    }
}

/// Returns `true` when the loaded font face & variation instance is functionally monospaced.
///
/// # Safety
/// `engine` must either be null or a valid `NativeEngine` pointer.
#[no_mangle]
pub unsafe extern "C" fn libaaa_engine_is_monospace(engine: *const NativeEngine) -> bool {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if engine.is_null() {
            set_last_error("engine pointer is null");
            return false;
        }
        (*engine).engine.is_monospace()
    }));
    res.unwrap_or(false)
}

/// Inspects a standalone TTF/OTF or TTC/OTC font collection and returns a JSON C string, or `NULL`
/// on error. The caller MUST free the returned string using `libaaa_string_free`.
///
/// # Safety
/// `font_data` must either be null or point to a valid readable buffer of at least `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn libaaa_inspect_font(font_data: *const u8, len: usize) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if font_data.is_null() || len == 0 {
            set_last_error("font_data is null or empty");
            return std::ptr::null_mut();
        }
        let bytes = std::slice::from_raw_parts(font_data, len);
        let json = match core_inspect_font(bytes) {
            Ok(info) => info.to_json(),
            Err(e) => {
                set_last_error(e);
                return std::ptr::null_mut();
            }
        };
        match CString::new(json) {
            Ok(c_str) => c_str.into_raw(),
            Err(e) => {
                set_last_error(format!("json contained interior NUL byte: {}", e));
                std::ptr::null_mut()
            }
        }
    }));

    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("internal panic in libaaa_inspect_font");
            std::ptr::null_mut()
        }
    }
}

/// Extracts a single face at `face_index` from a TTC/OTC collection into a newly allocated
/// standalone TTF/OTF byte buffer, writing its byte length to `out_len`. Returns `NULL` on error.
/// The caller MUST free the returned buffer using `libaaa_bytes_free(ptr, len)`.
///
/// # Safety
/// `font_data` must be readable for `len` bytes and `out_len` must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn libaaa_extract_font_face(
    font_data: *const u8,
    len: usize,
    face_index: u32,
    out_len: *mut usize,
) -> *mut u8 {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if !out_len.is_null() {
            *out_len = 0;
        }
        if font_data.is_null() || len == 0 || out_len.is_null() {
            set_last_error("font_data or out_len is null or empty");
            return std::ptr::null_mut();
        }
        let bytes = std::slice::from_raw_parts(font_data, len);
        match core_extract_font_face(bytes, face_index) {
            Ok(extracted) => {
                let boxed = extracted.into_boxed_slice();
                *out_len = boxed.len();
                Box::into_raw(boxed) as *mut u8
            }
            Err(e) => {
                set_last_error(e);
                std::ptr::null_mut()
            }
        }
    }));

    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("internal panic in libaaa_extract_font_face");
            std::ptr::null_mut()
        }
    }
}

/// Frees a byte buffer previously returned by `libaaa_extract_font_face`.
///
/// # Safety
/// `ptr` and `len` must match a buffer returned by `libaaa_extract_font_face` that has not already
/// been freed (passing null or `len == 0` is a safe no-op).
#[no_mangle]
pub unsafe extern "C" fn libaaa_bytes_free(ptr: *mut u8, len: usize) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() && len > 0 {
            let slice_ptr = std::ptr::slice_from_raw_parts_mut(ptr, len);
            let _ = Box::from_raw(slice_ptr);
        }
    }));
}

/// Frees a NativeEngine instance.
///
/// # Safety
/// `engine` must either be null or a pointer previously returned by `libaaa_engine_new`
/// that has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn libaaa_engine_free(engine: *mut NativeEngine) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !engine.is_null() {
            let _ = Box::from_raw(engine);
        }
    }));
}

/// Frees a string returned by `libaaa_engine_render` or `libaaa_engine_render_ex`.
///
/// # Safety
/// `ptr` must either be null or a pointer previously returned by `libaaa_engine_render`
/// or `libaaa_engine_render_ex` that has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn libaaa_string_free(ptr: *mut c_char) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if !ptr.is_null() {
            let _ = CString::from_raw(ptr);
        }
    }));
}

/// Renders monospace ASCII art. Returns a null-terminated UTF-8 C-string, or `NULL` on error.
/// The caller MUST free the returned string using `libaaa_string_free`.
///
/// # Safety
/// `engine` must be a valid `NativeEngine` pointer, `image_data` must be readable for `image_len`
/// bytes, and `preset` must either be null or a valid null-terminated C string.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn libaaa_engine_render(
    engine: *const NativeEngine,
    image_data: *const u8,
    image_len: usize,
    cols: u32,
    size_pt: f32,
    dpi: f32,
    top_k: usize,
    temp: f32,
    color: bool,
    html: bool,
    preset: *const c_char,
) -> *mut c_char {
    let mut opts = libaaa_render_options_default();
    opts.cols = cols;
    opts.size_pt = size_pt;
    opts.dpi = dpi;
    opts.top_k = top_k;
    opts.temp = temp;
    opts.color = color;
    opts.html = html;
    opts.preset = preset;
    libaaa_engine_render_ex(engine, image_data, image_len, &opts)
}

unsafe fn options_to_engine_config(opts: &LibaaaRenderOptions) -> EngineRenderConfig {
    let custom_whitelist = if opts.whitelist.is_null() {
        None
    } else {
        match CStr::from_ptr(opts.whitelist).to_str() {
            Ok(s) if !s.is_empty() => Some(s.to_string()),
            _ => None,
        }
    };

    let (preset, whitelist, allow_blocks) = if let Some(w) = custom_whitelist {
        (None, Some(w), true)
    } else {
        let preset = if opts.preset.is_null() {
            Some("ascii".to_string())
        } else {
            match CStr::from_ptr(opts.preset).to_str() {
                Ok(s) if !s.is_empty() => Some(s.to_string()),
                _ => None,
            }
        };
        (preset, None, false)
    };

    let font_name = if opts.font_name.is_null() {
        "CustomFont".to_string()
    } else {
        CStr::from_ptr(opts.font_name)
            .to_str()
            .unwrap_or("CustomFont")
            .to_string()
    };

    let layout = match opts.layout {
        LibaaaLayoutMode::Mono => LayoutMode::Mono,
        LibaaaLayoutMode::Proportional => LayoutMode::Proportional,
    };

    let color_mode = match opts.color_mode {
        LibaaaColorMode::Compensated => ColorMode::Compensated,
        LibaaaColorMode::ConstantValue => ColorMode::ConstantValue,
        LibaaaColorMode::Original => ColorMode::Original,
    };

    let line_height_mode = match opts.line_height_mode {
        LibaaaLineHeightMode::Hhea => LineHeightMode::Hhea,
        LibaaaLineHeightMode::Typo => LineHeightMode::Typo,
        LibaaaLineHeightMode::Win => LineHeightMode::Win,
    };
    let line_height_px = if opts.line_height_px.is_finite() && opts.line_height_px > 0.0 {
        Some(opts.line_height_px)
    } else {
        None
    };

    EngineRenderConfig {
        size_pt: opts.size_pt,
        dpi: opts.dpi,
        layout,
        line_height_mode,
        line_height_px,
        kern_threshold: opts.kern_threshold,
        preset,
        whitelist,
        blacklist: None,
        allow_blocks,
        html: opts.html,
        embed_font: opts.embed_font,
        font_name,
        render: RenderOptions {
            cols: opts.cols,
            top_k: opts.top_k,
            temp: opts.temp,
            use_color: opts.color,
            color_mode,
            invert: opts.invert,
            gamma: opts.gamma,
            sharpen: opts.sharpen,
            dither: opts.dither,
            repeat_penalty: opts.repeat_penalty,
            kern_threshold: opts.kern_threshold,
            seed: if opts.use_seed { Some(opts.seed) } else { None },
        },
    }
}

/// Extended render entrypoint exposing proportional layout, color modes, sharpening,
/// error diffusion, repetition penalty, kerning threshold, and deterministic seeding.
///
/// # Safety
/// `engine` must be a valid `NativeEngine` pointer, `image_data` must be readable for `image_len`
/// bytes, `options` must point to a valid `LibaaaRenderOptions`, and any non-null string fields
/// inside `options` must be valid null-terminated C strings.
#[no_mangle]
pub unsafe extern "C" fn libaaa_engine_render_ex(
    engine: *const NativeEngine,
    image_data: *const u8,
    image_len: usize,
    options: *const LibaaaRenderOptions,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if engine.is_null() || image_data.is_null() || image_len == 0 || options.is_null() {
            set_last_error("invalid null pointer or empty image_data");
            return std::ptr::null_mut();
        }

        let engine = &*engine;
        let opts = &*options;
        let image_bytes = std::slice::from_raw_parts(image_data, image_len);
        let cfg = options_to_engine_config(opts);

        let output = match engine.engine.render_bytes(image_bytes, &cfg) {
            Ok(out) => out.content,
            Err(e) => {
                set_last_error(e);
                return std::ptr::null_mut();
            }
        };

        match CString::new(output) {
            Ok(c_str) => c_str.into_raw(),
            Err(e) => {
                set_last_error(format!("output contained interior NUL byte: {}", e));
                std::ptr::null_mut()
            }
        }
    }));

    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("internal panic in libaaa_engine_render_ex");
            std::ptr::null_mut()
        }
    }
}

/// Decodes an animated GIF, APNG, or WebP and returns a self-contained animated HTML document
/// as a null-terminated UTF-8 C string, or `NULL` on error.
/// Pass `fps_override <= 0.0` to preserve native animation frame delays.
/// The caller MUST free the returned string using `libaaa_string_free`.
///
/// # Safety
/// `engine` must be a valid `NativeEngine` pointer, `anim_data` must be readable for `anim_len`
/// bytes, `options` must point to a valid `LibaaaRenderOptions`, and any non-null string fields
/// inside `options` must be valid null-terminated C strings.
#[no_mangle]
pub unsafe extern "C" fn libaaa_engine_render_animation_html(
    engine: *const NativeEngine,
    anim_data: *const u8,
    anim_len: usize,
    options: *const LibaaaRenderOptions,
    temporal_threshold: f32,
    loop_anim: bool,
    fps_override: f32,
) -> *mut c_char {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if engine.is_null() || anim_data.is_null() || anim_len == 0 || options.is_null() {
            set_last_error("invalid null pointer or empty anim_data");
            return std::ptr::null_mut();
        }

        let engine = &*engine;
        let opts = &*options;
        let anim_bytes = std::slice::from_raw_parts(anim_data, anim_len);
        let mut cfg = options_to_engine_config(opts);
        cfg.html = true;
        let fps = if fps_override.is_finite() && fps_override > 0.0 {
            Some(fps_override)
        } else {
            None
        };

        let html = match engine.engine.render_animation_bytes(
            anim_bytes,
            &cfg,
            temporal_threshold,
            loop_anim,
            fps,
        ) {
            Ok(out) => out.html_document.unwrap_or_default(),
            Err(e) => {
                set_last_error(e);
                return std::ptr::null_mut();
            }
        };

        match CString::new(html) {
            Ok(c_str) => c_str.into_raw(),
            Err(e) => {
                set_last_error(format!("output contained interior NUL byte: {}", e));
                std::ptr::null_mut()
            }
        }
    }));

    match res {
        Ok(ptr) => ptr,
        Err(_) => {
            set_last_error("internal panic in libaaa_engine_render_animation_html");
            std::ptr::null_mut()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_inputs_report_last_error_without_panicking() {
        unsafe {
            assert!(libaaa_engine_new(std::ptr::null(), 0).is_null());
            let err_ptr = libaaa_last_error();
            assert!(!err_ptr.is_null());
            let err = CStr::from_ptr(err_ptr).to_str().unwrap();
            assert!(err.contains("null"));

            let opts = libaaa_render_options_default();
            assert!(libaaa_engine_render_ex(std::ptr::null(), std::ptr::null(), 0, &opts).is_null());
            assert!(!libaaa_last_error().is_null());

            assert!(libaaa_engine_render_animation_html(
                std::ptr::null(),
                std::ptr::null(),
                0,
                &opts,
                0.03,
                true,
                0.0
            )
            .is_null());
            assert!(!libaaa_last_error().is_null());

            // Freeing null pointers is a safe no-op
            libaaa_engine_free(std::ptr::null_mut());
            libaaa_string_free(std::ptr::null_mut());
            libaaa_bytes_free(std::ptr::null_mut(), 0);
            assert!(!libaaa_engine_set_variations(std::ptr::null_mut(), std::ptr::null()));
            assert!(libaaa_inspect_font(std::ptr::null(), 0).is_null());
            let mut out_len = 0usize;
            assert!(libaaa_extract_font_face(std::ptr::null(), 0, 0, &mut out_len).is_null());
        }
    }

    #[test]
    fn inspect_extract_and_new_ex_work_on_bundled_font() {
        let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../web/fonts/Inter-Regular.ttf");
        let bytes = std::fs::read(&p).expect("bundled Inter-Regular.ttf");

        unsafe {
            let json_ptr = libaaa_inspect_font(bytes.as_ptr(), bytes.len());
            assert!(!json_ptr.is_null());
            let json = CStr::from_ptr(json_ptr).to_str().unwrap().to_string();
            libaaa_string_free(json_ptr);
            assert!(json.contains("Inter"));

            let mut out_len = 0usize;
            let extracted_ptr =
                libaaa_extract_font_face(bytes.as_ptr(), bytes.len(), 0, &mut out_len);
            assert!(!extracted_ptr.is_null());
            assert_eq!(out_len, bytes.len());

            let vars = CString::new("wght=700").unwrap();
            let engine = libaaa_engine_new_ex(extracted_ptr, out_len, 0, vars.as_ptr());
            assert!(!engine.is_null());
            assert!(!libaaa_engine_is_monospace(engine));
            assert!(libaaa_engine_set_variations(engine, std::ptr::null()));

            let bad_vars = CString::new("invalid_spec").unwrap();
            assert!(!libaaa_engine_set_variations(engine, bad_vars.as_ptr()));
            assert!(!libaaa_last_error().is_null());

            libaaa_engine_free(engine);
            libaaa_bytes_free(extracted_ptr, out_len);
        }
    }

    #[test]
    fn invalid_font_bytes_report_parse_error() {
        unsafe {
            let garbage = b"not a valid font file";
            let engine = libaaa_engine_new(garbage.as_ptr(), garbage.len());
            assert!(engine.is_null());
            let err = CStr::from_ptr(libaaa_last_error()).to_str().unwrap();
            assert!(err.contains("parse font"));
        }
    }

    #[test]
    fn default_options_match_expected_baseline() {
        let opts = libaaa_render_options_default();
        assert_eq!(opts.cols, 80);
        assert_eq!(opts.layout, LibaaaLayoutMode::Mono);
        assert_eq!(opts.color_mode, LibaaaColorMode::Compensated);
        assert_eq!(opts.line_height_mode, LibaaaLineHeightMode::Hhea);
        assert_eq!(opts.line_height_px, 0.0);
        assert!(opts.whitelist.is_null());
        assert!(!opts.invert);
        assert!(!opts.use_seed);
    }

    #[test]
    fn whitelist_option_overrides_preset_and_allows_block_chars() {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
        let font_bytes =
            std::fs::read(root.join("web/fonts/JetBrainsMono-Regular.ttf")).expect("JetBrainsMono");
        let img_bytes = std::fs::read(root.join("assets/sample.png")).expect("sample.png");

        unsafe {
            let engine = libaaa_engine_new(font_bytes.as_ptr(), font_bytes.len());
            assert!(!engine.is_null());

            let preset = CString::new("ascii").unwrap();
            let wl_bin = CString::new("01 ").unwrap();
            let mut opts = libaaa_render_options_default();
            opts.cols = 32;
            opts.size_pt = 12.0;
            opts.dpi = 72.0;
            opts.temp = 0.0;
            opts.preset = preset.as_ptr();
            opts.whitelist = wl_bin.as_ptr();

            let out_bin_ptr =
                libaaa_engine_render_ex(engine, img_bytes.as_ptr(), img_bytes.len(), &opts);
            assert!(!out_bin_ptr.is_null());
            let out_bin = CStr::from_ptr(out_bin_ptr).to_str().unwrap().to_string();
            libaaa_string_free(out_bin_ptr);
            assert!(!out_bin.is_empty());
            assert!(out_bin
                .chars()
                .all(|c| matches!(c, '0' | '1' | ' ' | '\n')));

            let wl_blocks = CString::new("█▓▒░ ").unwrap();
            opts.whitelist = wl_blocks.as_ptr();
            let out_blk_ptr =
                libaaa_engine_render_ex(engine, img_bytes.as_ptr(), img_bytes.len(), &opts);
            assert!(!out_blk_ptr.is_null());
            let out_blk = CStr::from_ptr(out_blk_ptr).to_str().unwrap().to_string();
            libaaa_string_free(out_blk_ptr);
            assert!(out_blk
                .chars()
                .all(|c| matches!(c, '█' | '▓' | '▒' | '░' | ' ' | '\n')));
            assert!(out_blk
                .chars()
                .any(|c| matches!(c, '█' | '▓' | '▒' | '░')));

            libaaa_engine_free(engine);
        }
    }
}
