# libaaa

`libaaa` (*Advanced ASCII Art*) is a font-aware ASCII and proportional typesetting art engine written in Rust.

Rather than mapping pixel brightness through a static character ramp, `libaaa` rasterizes the target TrueType/OpenType font (including TTC/OTC collections and OpenType Variable Fonts) at the exact requested point size and DPI, indexes every glyph with a two-stage structural descriptor, and renders either a fixed-column monospace grid or a variable-width proportional layout with OpenType kerning and ligature avoidance.

Live Demo (WebAssembly): https://ecspoo.github.io/libaaa/

![Original, Color, Monochrome, and Inverted Comparison](assets/comparison.png)

---

## Core Architecture

### 1. Two-Stage Structural Matching (`features.rs`, `matcher.rs`)

Each glyph and image tile is evaluated in two stages:

- **Stage 1 (20D KD-Tree Coarse Recall)**
  - Dims 0-7: `2x4` spatial intensity grid.
  - Dims 8-15: 8-bin Histogram of Oriented Gradients (Sobel) with smooth magnitude damping to suppress noise in flat regions.
  - Dims 16-17: Normalized stroke centroid `(x, y)`.
  - Dim 18: RMS Laplacian sharpness.
  - Dim 19: Global ink density.
  - All spatial and density dimensions are normalized against the loaded font library's actual maximum ink density, preventing highlights and midtones from saturating on the densest glyphs.
- **Stage 2 (8x8 PSF Raster Re-ranking)**
  - Candidates recalled from the KD-Tree are re-ranked against an `8x8` binomially blurred raster template via RMSE, combined with an optional adjacent repetition penalty and Top-K temperature sampling.

### 2. Proportional Typesetting Engine (`--layout proportional`)

Most ASCII art tools require strict monospace fonts. `libaaa` includes an opt-in proportional typesetting engine capable of aligning arbitrary proportional fonts (e.g. Arial, Calibri, Georgia, Times New Roman) to sub-pixel right-edge accuracy as plain text:

- **Aspect-Adapted Width Buckets**: Glyphs are grouped by quantized `advance_width`, each bucket maintaining its own KD-Tree and canonical grid (`8x32` for narrow glyphs, `16x32` for medium, `24x24` for wide/CJK) under a shared density normalization scale.
- **Area-Weighted 1D Dynamic Programming**: Each row is solved globally by minimizing `sum(actual_advance * match_error)` with sub-pixel cursor tracking (`f32`), eliminating narrow-glyph bias and aligning character boundaries with vertical image edges.
- **OpenType Kerning & Ligature Avoidance (`shaping.rs`)**: Reads `GPOS` Pair Adjustment (falling back to legacy `kern`) and `GSUB` default ligatures (`liga`, `clig`, `rlig`) directly from the font binary. Candidates triggering a ligature or a kerning shift above `--kern-threshold` fall back to the next clean candidate; if all candidates kern, the minimum-shift non-ligature glyph is selected and its kerning offset is accumulated into the cursor position.

### 3. Tone, Texture, and Perceptual Color (`color.rs`, `generator.rs`)

- **Matching Pre-processing**: Optional Unsharp Mask edge sharpening (`--sharpen`), gamma (`--gamma`), and brightness inversion (`--invert` for light backgrounds) are applied exclusively to the matching luminance buffer, leaving color sampling untouched.
- **Error Diffusion**: Floyd-Steinberg cell dithering in monospace mode and vertical row-to-row error diffusion in proportional mode (`--dither`).
- **Linear RGB & Oklab Color**: Tile colors are averaged in linear light. Default `--color-mode compensated` adjusts foreground perceptual lightness `L` in Oklab space relative to glyph ink density to avoid double-darkening; `constant` and `original` modes are also available.
- **Compact Output**: Adjacent characters sharing identical RGB colors are merged into single ANSI runs or HTML `<span>` elements.

### 4. Monospace Self-Healing & Multi-Core Execution

- In default `--layout mono` mode, fonts whose dominant glyph width accounts for at least 70% of the filtered charset (such as dual-width CJK fonts) automatically discard minority mismatched glyphs while reporting a structured warning. Strictly proportional fonts are rejected with a diagnostic error.
- Desktop targets (`cli`, `ffi`, `python`) enable the `parallel` feature (`rayon`) for multi-core library indexing and proportional DP candidate precomputation; `wasm` compiles cleanly single-threaded.

---

## Workspace Structure

```text
libaaa/
├── Cargo.toml
├── LICENSE
├── README.md
├── assets/
│   ├── animation_demo.gif      # Animated Original / Monospace / Proportional comparison
│   ├── comparison.png          # Original / Color / Monochrome / Inverted visual comparison
│   ├── sample.png              # Procedural reference test image
│   └── sample.gif              # Procedural bouncing-sphere orbit animation
├── web/                        # Static browser WASM demo (Web Worker + self-hosted OFL fonts)
└── crates/
    ├── core/                   # Core engine, feature extraction, KD-Tree, DP, OpenType shaping
    │   └── src/
    │       ├── animation.rs    # GIF/APNG/WebP frame decoding, temporal cache, animated HTML export
    │       ├── color.rs        # Linear RGB, Oklab, HSV conversion and tinting modes
    │       ├── decode.rs       # Magic-byte image decoding and EXIF orientation correction
    │       ├── engine.rs       # Unified thread-safe Engine facade with library cache
    │       ├── features.rs     # Zero-allocation resampling, 20D signature, 8x8 PSF raster
    │       ├── font.rs         # Font loading, filtered rasterization, sub-pixel metrics
    │       ├── generator.rs    # Monospace & proportional rendering, ANSI/HTML formatters
    │       ├── matcher.rs      # Monospace two-stage matcher & proportional 1D DP solver
    │       ├── preset.rs       # Shared charset presets (simple, ascii, extended, cjk)
    │       └── shaping.rs      # OpenType GPOS/kern and GSUB ligature extraction
    ├── cli/                    # Command-line interface (stderr diagnostics, stdout output)
    ├── wasm/                   # WebAssembly / JS bindings (wasm-bindgen)
    ├── python/                 # Python native extension (PyO3 / maturin)
    └── ffi/                    # C/C++ ABI bindings (cbindgen)
```

---

## CLI Usage

Build the release binary:

```bash
cargo build --release -p libaaa-cli
```

### 1. Inspect a Font

```bash
cargo run --release -p libaaa-cli -- test-font \
  --path /path/to/font.ttf \
  --size 12 --dpi 96
```

### 2. Monospace Pure Text (stdin/stdout pipeline)

Diagnostics write to `stderr` (suppress with `-q/--quiet`); rendered data writes to `stdout`:

```bash
cargo run --release -p libaaa-cli -- generate \
  --font /path/to/Consolas.ttf \
  --cols 100 --preset ascii \
  < assets/sample.png > out.txt
```

### 3. Colored Self-Contained HTML

```bash
cargo run --release -p libaaa-cli -- generate \
  --input assets/sample.png \
  --font /path/to/Consolas.ttf \
  --cols 100 --preset ascii \
  --html --color --color-mode compensated --seed 42 \
  > out.html
```

### 4. Proportional Typesetting Mode

Works with arbitrary proportional `.ttf`/`.otf` fonts:

```bash
cargo run --release -p libaaa-cli -- generate \
  --input assets/sample.png \
  --font /path/to/Arial.ttf \
  --cols 100 --preset ascii \
  --layout proportional \
  --html --color --seed 42 \
  > out_proportional.html
```

Light background (dark ink on white):

```bash
cargo run --release -p libaaa-cli -- generate \
  --input assets/sample.png \
  --font /path/to/Arial.ttf \
  --cols 100 --preset ascii \
  --layout proportional --invert --html \
  > out_light.html
```

### 5. CJK Ideograph Art

For large CJK fonts (10-20 MB), pass `--embed-font false` to avoid embedding the entire font binary in HTML:

```bash
cargo run --release -p libaaa-cli -- generate \
  --input assets/sample.png \
  --font /path/to/NotoSansSC.ttf \
  --cols 100 --preset cjk \
  --html --embed-font false --font-name "Noto Sans SC" --color \
  > out_cjk.html
```

### 6. Animation (GIF / APNG / Animated WebP)

![Animated Original vs Monospace (Consolas) vs Proportional (Arial)](assets/animation_demo.gif)

Play a GIF, APNG, or animated WebP in the terminal (format detected by magic bytes):

```bash
cargo run --release -p libaaa-cli -- animate \
  --input assets/sample.gif \
  --font /path/to/Consolas.ttf \
  --cols 80 --preset ascii --color --loops 0
```

Export self-contained animated HTML (supports both `mono` and `proportional` layouts):

```bash
cargo run --release -p libaaa-cli -- animate \
  --input assets/sample.gif \
  --font /path/to/Arial.ttf \
  --cols 80 --preset ascii --layout proportional \
  --html --color -o animation.html
```

### 7. Video Frame Stream (FFmpeg Pipe)

Pipe raw video frames from `ffmpeg` directly into `stream` without linking any native video libraries:

```bash
ffmpeg -i input.mp4 -vf scale=160:-1 -f rawvideo -pix_fmt rgb24 - 2>/dev/null | \
  cargo run --release -p libaaa-cli -- stream \
    --font /path/to/Consolas.ttf \
    --width 160 --height 90 --cols 80 --preset ascii --color --fps 24
```

Both `animate` and `stream` default to `--temp 0.0` and apply temporal luma stabilization (`--temporal-threshold 0.03`) to prevent static background flicker and skip unchanged regions.

### Key `generate` Options

| Option | Default | Description |
| :--- | :--- | :--- |
| `--layout <mono\|proportional>` | `mono` | Fixed monospace grid or variable-width 1D DP layout |
| `--face-index <u32>` | `0` | Face index inside a TTC/OTC font collection |
| `--var <TAG=VALUE>` | none | Variable font axis coordinates (repeatable or comma-separated, e.g. `--var wght=700`) |
| `--line-height-mode <hhea\|typo\|win>` | `hhea` | Vertical line-height metric source (`typo`/`auto` respects `OS/2.fsSelection` `USE_TYPO_METRICS`; `win` follows DirectWrite) |
| `--line-height-px <f32>` | none | Optional explicit line height in pixels overriding automatic font metrics |
| `--cols <u32>` | `80` | Columns (proportional: target width in average glyph widths) |
| `--preset <simple\|ascii\|extended\|cjk>` | none | Built-in character set whitelist |
| `--color` | `false` | Enable ANSI TrueColor or HTML color output |
| `--color-mode <mode>` | `compensated` | Color strategy: `compensated` (Oklab), `constant`, or `original` |
| `--invert` | `false` | Light background / dark text inversion |
| `--gamma <f32>` | `1.0` | Matching luma gamma |
| `--sharpen <f32>` | `0.35` | Unsharp mask strength on matching luma (`0` disables) |
| `--dither <f32>` | `0.25` | Error diffusion strength (`0` disables) |
| `--repeat-penalty <f32>` | `0.06` | Adjacent identical glyph penalty (`0` disables) |
| `--kern-threshold <f32>` | `0.25` | Pixel kerning threshold for fallback avoidance (proportional) |
| `--top-k <usize>` | `5` | Candidate pool size for sampling |
| `--temp <f32>` | `0.1` | Softmax sampling temperature (`0` for deterministic top-1) |
| `--seed <u64>` | none | Deterministic RNG seed |
| `-o, --output <PATH>` | stdout | Write UTF-8 output directly to file |
| `-q, --quiet` | `false` | Suppress diagnostic output on `stderr` |

---

## Multi-Language Bindings

All bindings share `libaaa_core::engine::Engine` with automatic glyph library caching across repeated calls, optional custom character `whitelist` (overriding `preset` and permitting block elements when non-empty), and configurable line-height metrics (`line_height_mode`: `"hhea"` | `"typo"` / `"auto"` | `"win"`, plus optional `line_height_px` override):

- **WebAssembly (`crates/wasm`)**: Build with `RUSTFLAGS="-C target-feature=+simd128" wasm-pack build crates/wasm --target web` (or `cargo build --release -p libaaa-wasm --target wasm32-unknown-unknown` + `wasm-bindgen --target web`). Exposes `WasmEngine` (`new`, `from_options`, `set_variations`, `face_index`, `is_monospace`, `render`, `render_with_options`, `render_structured`, `render_animation`, with optional trailing `whitelist`) plus `inspect_font` and `extract_font_face`.
- **Python (`crates/python`)**: Build with `maturin develop --release -m crates/python/Cargo.toml`. Releases the GIL during rendering and exposes `PythonEngine(font_bytes, face_index=0, variations="")` (`set_variations`, `face_index`, `is_monospace`, `render`, `render_structured`, `render_animation_html`, `render_animation_frames`, with optional `whitelist=None`) plus `inspect_font` and `extract_font_face`.
- **C/C++ FFI (`crates/ffi`)**: Generate C header via `cbindgen --config crates/ffi/cbindgen.toml --crate libaaa-ffi --output libaaa.h`. Exposes `libaaa_engine_new`, `libaaa_engine_new_ex` (`face_index`, `variations`), `libaaa_engine_set_variations`, `libaaa_engine_is_monospace`, `libaaa_inspect_font`, `libaaa_extract_font_face`, `libaaa_engine_render`, `libaaa_engine_render_ex` (with `LibaaaRenderOptions`, including `LibaaaLineHeightMode`, `line_height_px`, and `whitelist`), and `libaaa_engine_render_animation_html`; all `extern "C"` entrypoints guard against unwinding and report errors via `libaaa_last_error()`.

---

## Web Demo (Local Preview)

`web/` contains a self-contained static browser demo (zero external network dependencies) running `libaaa-wasm` inside a Web Worker. To preview locally:

```bash
RUSTFLAGS="-C target-feature=+simd128" cargo build --release -p libaaa-wasm --target wasm32-unknown-unknown
wasm-bindgen target/wasm32-unknown-unknown/release/libaaa_wasm.wasm --target web --out-dir web/pkg
python -m http.server 8000
```

Then open `http://127.0.0.1:8000/web/`.

---

## Testing

```bash
cargo check --workspace
cargo test -p libaaa-core
```
