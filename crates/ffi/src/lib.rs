use libaaa_core::color::ColorMode;
use libaaa_core::engine::{Engine, EngineRenderConfig};
use libaaa_core::font::LineHeightMode;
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

/// Creates a new NativeEngine instance from raw font bytes.
/// The caller is responsible for freeing the engine using `libaaa_engine_free`.
///
/// # Safety
/// `font_data` must either be null or point to a valid readable buffer of at least `len` bytes.
#[no_mangle]
pub unsafe extern "C" fn libaaa_engine_new(font_data: *const u8, len: usize) -> *mut NativeEngine {
    let res = catch_unwind(AssertUnwindSafe(|| {
        clear_last_error();
        if font_data.is_null() || len == 0 {
            set_last_error("font_data is null or empty");
            return std::ptr::null_mut();
        }
        let font_bytes = std::slice::from_raw_parts(font_data, len);
        match Engine::new(font_bytes.to_vec()) {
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
            set_last_error("internal panic in libaaa_engine_new");
            std::ptr::null_mut()
        }
    }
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
    let preset = if opts.preset.is_null() {
        Some("ascii".to_string())
    } else {
        match CStr::from_ptr(opts.preset).to_str() {
            Ok(s) if !s.is_empty() => Some(s.to_string()),
            _ => None,
        }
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
        whitelist: None,
        blacklist: None,
        allow_blocks: false,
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
        assert!(!opts.invert);
        assert!(!opts.use_seed);
    }
}
