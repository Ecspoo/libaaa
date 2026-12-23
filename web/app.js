const BUILTIN_FONTS = {
  inter: {
    label: "Inter",
    url: "./fonts/Inter-Regular.ttf",
    fallback: "sans-serif",
  },
  "ibm-plex-serif": {
    label: "IBM Plex Serif",
    url: "./fonts/IBMPlexSerif-Regular.ttf",
    fallback: "serif",
  },
  "jetbrains-mono": {
    label: "JetBrains Mono",
    url: "./fonts/JetBrainsMono-Regular.ttf",
    fallback: "monospace",
  },
};

const state = {
  imageBytes: null,
  imageName: "sample.png",
  isAnimated: false,
  fontBytes: null,
  fontLabel: "Inter",
  fontFallback: "sans-serif",
  fontIsMonospace: false,
  fontReady: false,
  layout: "proportional",
  preset: "ascii",
  cols: 64,
  color: true,
  colorMode: "compensated",
  invert: false,
  gamma: 1.0,
  sharpen: 0.35,
  dither: 0.25,
  repeatPenalty: 0.06,
  temp: 0.05,
  kernThreshold: 0.25,
  temporalThreshold: 0.03,
  fitMode: true,
  // Animation playback & synchronized original overlay
  frames: [],
  frameIndex: 0,
  paused: false,
  animTimer: null,
  showingOriginal: false,
  stagedSource: null,
  displayedSource: null,
  // Worker coordination & atomic font/source swap
  reqSeq: 0,
  fontSeq: 0,
  activeFontReqId: 0,
  fontFamilySeq: 0,
  stagedFont: null,
  displayedFont: null,
  renderInFlight: false,
  pendingRender: false,
  activeRenderId: 0,
  activeRenderMeta: null,
  exportHandlers: new Map(),
};

const fontCache = new Map();
const worker = new Worker("./worker.js", { type: "module" });

// DOM references
const el = {
  sourceMeta: document.getElementById("source-meta"),
  fontMeta: document.getElementById("font-meta"),
  layoutNote: document.getElementById("layout-note"),
  imageInput: document.getElementById("image-input"),
  fontSelect: document.getElementById("font-select"),
  fontInput: document.getElementById("font-input"),
  btnLayoutMono: document.getElementById("btn-layout-mono"),
  btnLayoutProp: document.getElementById("btn-layout-prop"),
  presetSelect: document.getElementById("preset-select"),
  colsRange: document.getElementById("cols-range"),
  colsVal: document.getElementById("cols-val"),
  colorModeRow: document.getElementById("color-mode-row"),
  colorModeSelect: document.getElementById("color-mode-select"),
  gammaRange: document.getElementById("gamma-range"),
  gammaVal: document.getElementById("gamma-val"),
  sharpenRange: document.getElementById("sharpen-range"),
  sharpenVal: document.getElementById("sharpen-val"),
  ditherRange: document.getElementById("dither-range"),
  ditherVal: document.getElementById("dither-val"),
  repeatRange: document.getElementById("repeat-range"),
  repeatVal: document.getElementById("repeat-val"),
  tempRange: document.getElementById("temp-range"),
  tempVal: document.getElementById("temp-val"),
  kernRange: document.getElementById("kern-range"),
  kernVal: document.getElementById("kern-val"),
  temporalRange: document.getElementById("temporal-range"),
  temporalVal: document.getElementById("temporal-val"),
  btnCopy: document.getElementById("btn-copy"),
  btnDlTxt: document.getElementById("btn-dl-txt"),
  btnDlHtml: document.getElementById("btn-dl-html"),
  statusSpinner: document.getElementById("status-spinner"),
  statusText: document.getElementById("status-text"),
  progressTrack: document.getElementById("progress-track"),
  progressFill: document.getElementById("progress-fill"),
  animControls: document.getElementById("anim-controls"),
  btnPlayPause: document.getElementById("btn-play-pause"),
  frameCounter: document.getElementById("frame-counter"),
  btnCompare: document.getElementById("btn-compare"),
  btnFit: document.getElementById("btn-fit"),
  viewport: document.getElementById("viewport"),
  canvasFrame: document.getElementById("canvas-frame"),
  stage: document.getElementById("stage"),
  originalOverlay: document.getElementById("original-overlay"),
  originalCanvas: document.getElementById("original-canvas"),
  dropzone: document.getElementById("dropzone"),
  dropHint: document.getElementById("drop-hint"),
};

let progressHideTimer = null;

function setStatus(text) {
  el.statusText.textContent = text;
}

function setProgress(mode, value = 0) {
  if (progressHideTimer !== null) {
    clearTimeout(progressHideTimer);
    progressHideTimer = null;
  }

  if (mode === "idle") {
    el.statusSpinner.classList.add("hidden");
    el.progressTrack.classList.remove("indeterminate");
    if (el.progressTrack.classList.contains("active")) {
      el.progressFill.style.width = "100%";
      progressHideTimer = setTimeout(() => {
        el.progressTrack.classList.remove("active");
        el.progressFill.style.width = "0%";
        progressHideTimer = null;
      }, 180);
    }
    return;
  }

  el.statusSpinner.classList.remove("hidden");
  el.progressTrack.classList.add("active");
  if (mode === "indeterminate") {
    el.progressTrack.classList.add("indeterminate");
    el.progressFill.style.width = "";
  } else {
    el.progressTrack.classList.remove("indeterminate");
    const pct = Math.max(0, Math.min(100, value * 100));
    el.progressFill.style.width = `${pct.toFixed(1)}%`;
  }
}

function detectAnimatedBytes(bytes) {
  if (bytes.length >= 6) {
    const hdr = String.fromCharCode(...bytes.slice(0, 6));
    if (hdr === "GIF87a" || hdr === "GIF89a") return true;
  }
  // APNG contains an acTL chunk before IDAT
  if (
    bytes.length > 16 &&
    bytes[0] === 0x89 &&
    bytes[1] === 0x50 &&
    bytes[2] === 0x4e &&
    bytes[3] === 0x47
  ) {
    let pos = 8;
    while (pos + 12 <= bytes.length) {
      const len =
        ((bytes[pos] << 24) |
          (bytes[pos + 1] << 16) |
          (bytes[pos + 2] << 8) |
          bytes[pos + 3]) >>>
        0;
      const ty = String.fromCharCode(
        bytes[pos + 4],
        bytes[pos + 5],
        bytes[pos + 6],
        bytes[pos + 7]
      );
      if (ty === "acTL") return true;
      if (ty === "IDAT") break;
      pos += 12 + len;
    }
  }
  // Animated WebP contains an ANIM chunk inside RIFF/WEBP
  if (
    bytes.length > 24 &&
    String.fromCharCode(...bytes.slice(0, 4)) === "RIFF" &&
    String.fromCharCode(...bytes.slice(8, 12)) === "WEBP"
  ) {
    let pos = 12;
    while (pos + 8 <= bytes.length) {
      const ty = String.fromCharCode(
        bytes[pos],
        bytes[pos + 1],
        bytes[pos + 2],
        bytes[pos + 3]
      );
      const len =
        (bytes[pos + 4] |
          (bytes[pos + 5] << 8) |
          (bytes[pos + 6] << 16) |
          (bytes[pos + 7] << 24)) >>>
        0;
      if (ty === "ANIM") return true;
      pos += 8 + len + (len & 1);
    }
  }
  return false;
}

async function fetchWithFallback(paths) {
  let lastErr = null;
  for (const p of paths) {
    try {
      const res = await fetch(p);
      if (res.ok) {
        return new Uint8Array(await res.arrayBuffer());
      }
      lastErr = new Error(`${p}: HTTP ${res.status}`);
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error("failed to fetch asset");
}

function stopAnimation() {
  if (state.animTimer !== null) {
    clearTimeout(state.animTimer);
    state.animTimer = null;
  }
}

function updateFrameCounter() {
  const cur = String(state.frameIndex + 1).padStart(2, "0");
  const tot = String(state.frames.length).padStart(2, "0");
  el.frameCounter.textContent = `${cur} / ${tot}`;
}

function drawOriginalFrame(idx) {
  const src = state.displayedSource?.sourceFrames;
  if (!src || !src.frames.length) return false;
  const frame = src.frames[idx % src.frames.length];
  if (!frame) return false;
  if (el.originalCanvas.width !== src.width || el.originalCanvas.height !== src.height) {
    el.originalCanvas.width = src.width;
    el.originalCanvas.height = src.height;
  }
  const ctx = el.originalCanvas.getContext("2d");
  if (ctx) {
    ctx.putImageData(frame, 0, 0);
  }
  return true;
}

function showFrame(idx) {
  if (!state.frames.length) return;
  state.frameIndex = idx % state.frames.length;
  el.stage.innerHTML = state.frames[state.frameIndex].body;
  updateFrameCounter();
  if (state.showingOriginal) {
    drawOriginalFrame(state.frameIndex);
  }
}

function scheduleNextFrame() {
  stopAnimation();
  if (state.paused || state.frames.length <= 1) return;
  const delay = state.frames[state.frameIndex].delayMs || 80;
  state.animTimer = setTimeout(() => {
    showFrame((state.frameIndex + 1) % state.frames.length);
    scheduleNextFrame();
  }, delay);
}

function applyStageFit() {
  el.viewport.classList.toggle("fit-mode", state.fitMode);
  el.stage.style.transform = "none";
  el.canvasFrame.style.width = "";
  el.canvasFrame.style.height = "";

  if (!state.fitMode) return;

  const vp = el.viewport.getBoundingClientRect();
  const availW = Math.max(120, vp.width - 72);
  const availH = Math.max(120, vp.height - 72);
  const natural = el.stage.getBoundingClientRect();
  if (natural.width <= 0 || natural.height <= 0) return;

  const scale = Math.min(availW / natural.width, availH / natural.height, 1.0);
  el.stage.style.transform = `scale(${scale.toFixed(4)})`;
  el.canvasFrame.style.width = `${Math.ceil(natural.width * scale + 24)}px`;
  el.canvasFrame.style.height = `${Math.ceil(natural.height * scale + 24)}px`;
}

function buildRenderOpts({ html, embedFont, colorOverride } = {}) {
  const useColor = typeof colorOverride === "boolean" ? colorOverride : state.color;
  return {
    cols: state.cols,
    sizePt: 12.0,
    dpi: 96.0,
    topK: 5,
    temp: state.isAnimated ? 0.0 : state.temp,
    color: useColor,
    html: Boolean(html),
    preset: state.preset === "all" ? "" : state.preset,
    layout: state.layout,
    colorMode: state.colorMode,
    invert: state.invert,
    gamma: state.gamma,
    sharpen: state.sharpen,
    dither: state.dither,
    repeatPenalty: state.repeatPenalty,
    kernThreshold: state.kernThreshold,
    embedFont: Boolean(embedFont),
    fontName: state.fontLabel || "CustomFont",
    seed: 42,
    temporalThreshold: state.temporalThreshold,
  };
}

function requestRender() {
  if (!state.fontReady || !state.imageBytes) return;
  if (state.renderInFlight) {
    state.pendingRender = true;
    return;
  }
  state.renderInFlight = true;
  state.pendingRender = false;
  const id = ++state.reqSeq;
  state.activeRenderId = id;
  state.activeRenderMeta = {
    font: state.stagedFont,
    source: state.stagedSource,
    invert: state.invert,
    isAnimated: state.isAnimated,
    layout: state.layout,
    cols: state.cols,
    color: state.color,
    colorMode: state.colorMode,
  };
  setProgress("determinate", 0);
  setStatus(state.isAnimated ? "rendering animation... 0%" : "rendering... 0%");

  worker.postMessage({
    type: "render",
    id,
    imageBytes: state.imageBytes.buffer.slice(0),
    isAnimated: state.isAnimated,
    opts: buildRenderOpts({ html: true, embedFont: false }),
    forExport: false,
  });
}

function requestExport(kind) {
  return new Promise((resolve, reject) => {
    if (!state.fontReady || !state.imageBytes) {
      reject(new Error("engine not ready"));
      return;
    }
    const id = ++state.reqSeq;
    state.exportHandlers.set(id, { resolve, reject });
    const isHtml = kind === "html";
    worker.postMessage({
      type: "render",
      id,
      imageBytes: state.imageBytes.buffer.slice(0),
      isAnimated: state.isAnimated && isHtml,
      opts: buildRenderOpts({
        html: isHtml,
        embedFont: isHtml,
        colorOverride: isHtml ? state.color : false,
      }),
      forExport: true,
      exportKind: kind,
    });
  });
}

async function stageBrowserFont(fontBytes, fallback) {
  const family = `LibaaaFont_${++state.fontFamilySeq}`;
  const face = new FontFace(family, fontBytes.slice().buffer);
  const loaded = await face.load();
  document.fonts.add(loaded);
  return { family, fallback, face: loaded };
}

function commitDisplayedFont(nextFont) {
  if (!nextFont || state.displayedFont === nextFont) return;
  const prev = state.displayedFont;
  el.stage.style.fontFamily = `"${nextFont.family}", ${nextFont.fallback}`;
  state.displayedFont = nextFont;
  if (prev && prev !== state.stagedFont) {
    document.fonts.delete(prev.face);
  }
}

async function applyFontBytes(bytes, label, fallback = "sans-serif", fontSeq = ++state.fontSeq) {
  state.fontReady = false;
  state.renderInFlight = false;
  state.activeRenderId = 0;
  state.activeRenderMeta = null;
  state.fontBytes = bytes;
  state.fontLabel = label;
  state.fontFallback = fallback;
  el.fontMeta.textContent = `${label} · ${(bytes.length / 1024).toFixed(0)} KB`;
  setProgress("indeterminate");
  setStatus(`loading font ${label}...`);

  const staged = await stageBrowserFont(bytes, fallback);
  if (fontSeq !== state.fontSeq) {
    document.fonts.delete(staged.face);
    return;
  }

  // Keep the currently displayed canvas font untouched until the new render completes
  const prevStaged = state.stagedFont;
  state.stagedFont = staged;
  if (prevStaged && prevStaged !== state.displayedFont) {
    document.fonts.delete(prevStaged.face);
  }

  const id = ++state.reqSeq;
  state.activeFontReqId = id;
  worker.postMessage({
    type: "setFont",
    id,
    fontBytes: bytes.buffer.slice(0),
  });
}

async function loadBuiltinFont(key) {
  const spec = BUILTIN_FONTS[key];
  if (!spec) return;
  const seq = ++state.fontSeq;
  try {
    let bytes = fontCache.get(key);
    if (!bytes) {
      el.fontMeta.textContent = `fetching ${spec.label}...`;
      setProgress("indeterminate");
      setStatus(`fetching font ${spec.label}...`);
      const res = await fetch(spec.url);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      bytes = new Uint8Array(await res.arrayBuffer());
      fontCache.set(key, bytes);
    }
    if (seq !== state.fontSeq) return;
    await applyFontBytes(bytes, spec.label, spec.fallback, seq);
  } catch (err) {
    if (seq !== state.fontSeq) return;
    el.fontMeta.textContent = "fetch failed";
    setProgress("idle");
    setStatus(`font load failed (${err.message}); upload a local .ttf/.otf`);
  }
}

function commitDisplayedSource(nextSource) {
  if (!nextSource || state.displayedSource === nextSource) return;
  const prev = state.displayedSource;
  el.originalOverlay.src = nextSource.objectUrl;
  state.displayedSource = nextSource;
  if (prev && prev !== state.stagedSource && prev.objectUrl) {
    URL.revokeObjectURL(prev.objectUrl);
  }
}

function applyImageBytes(bytes, name) {
  state.imageBytes = bytes;
  state.imageName = name;
  state.isAnimated = detectAnimatedBytes(bytes);

  const blob = new Blob([bytes]);
  const nextSource = {
    objectUrl: URL.createObjectURL(blob),
    isAnimated: state.isAnimated,
    sourceFrames: null,
    decodeId: 0,
  };

  // Keep the currently displayed Original overlay untouched until the new render completes
  const prevStaged = state.stagedSource;
  state.stagedSource = nextSource;
  if (prevStaged && prevStaged !== state.displayedSource && prevStaged.objectUrl) {
    URL.revokeObjectURL(prevStaged.objectUrl);
  }

  if (state.isAnimated) {
    const decodeId = ++state.reqSeq;
    nextSource.decodeId = decodeId;
    worker.postMessage({
      type: "decodeSourceFrames",
      id: decodeId,
      imageBytes: bytes.buffer.slice(0),
      maxDim: 512,
    });
  }

  const kb = (bytes.length / 1024).toFixed(0);
  el.sourceMeta.textContent = `${name} · ${kb} KB${state.isAnimated ? " · anim" : ""}`;
  // Keep multi-frame proportional animation responsive in single-threaded WASM
  if (state.isAnimated && state.layout === "proportional" && state.cols > 44) {
    state.cols = 44;
    el.colsRange.value = "44";
    el.colsVal.textContent = "44";
  }
  requestRender();
}

async function loadSample(filename) {
  try {
    setStatus(`loading ${filename}...`);
    const isLocalWebSubdir = /(^|\/)web(\/|$)/.test(window.location.pathname);
    const paths = isLocalWebSubdir
      ? [`../assets/${filename}`, `./assets/${filename}`]
      : [`./assets/${filename}`, `../assets/${filename}`];
    const bytes = await fetchWithFallback(paths);
    applyImageBytes(bytes, filename);
  } catch (err) {
    setStatus(`failed to load ${filename}: ${err.message}`);
  }
}

function updateLayoutButtons() {
  el.btnLayoutMono.disabled = !state.fontIsMonospace;
  el.btnLayoutMono.classList.toggle("active", state.layout === "mono");
  el.btnLayoutProp.classList.toggle("active", state.layout === "proportional");
  el.layoutNote.textContent = state.fontIsMonospace ? "monospace font" : "proportional font";
}

function syncControlStates() {
  el.colorModeRow.style.opacity = state.color ? "1" : "0.4";
  el.colorModeSelect.disabled = !state.color;
}

worker.onerror = (err) => {
  state.renderInFlight = false;
  setProgress("idle");
  setStatus(`worker error: ${err.message || err}`);
};

worker.onmessage = (event) => {
  const msg = event.data;

  if (msg.type === "sourceFrames") {
    const target =
      state.stagedSource?.decodeId === msg.id
        ? state.stagedSource
        : state.displayedSource?.decodeId === msg.id
        ? state.displayedSource
        : null;
    if (!target) return;
    const imageDatas = msg.frames.map(
      (buf) => new ImageData(new Uint8ClampedArray(buf), msg.width, msg.height)
    );
    target.sourceFrames = { width: msg.width, height: msg.height, frames: imageDatas };
    if (target === state.displayedSource && state.showingOriginal && state.frames.length > 0) {
      el.originalOverlay.classList.add("hidden");
      el.originalCanvas.classList.remove("hidden");
      drawOriginalFrame(state.frameIndex);
    }
    return;
  }

  if (msg.type === "fontReady") {
    if (msg.id !== state.activeFontReqId) return;
    state.fontReady = true;
    state.fontIsMonospace = msg.isMonospace;
    if (!state.fontIsMonospace && state.layout === "mono") {
      state.layout = "proportional";
    }
    updateLayoutButtons();
    requestRender();
    return;
  }

  if (msg.type === "progress") {
    if (msg.id !== state.activeRenderId) return;
    const pct = Math.round(msg.progress * 100);
    setProgress("determinate", msg.progress);
    const meta = state.activeRenderMeta;
    const label = meta?.isAnimated ? "rendering animation..." : "rendering...";
    setStatus(`${label} ${pct}%`);
    return;
  }

  if (msg.forExport) {
    const handler = state.exportHandlers.get(msg.id);
    if (handler) {
      state.exportHandlers.delete(msg.id);
      if (msg.type === "error") {
        handler.reject(new Error(msg.message));
      } else {
        handler.resolve(msg);
      }
    }
    return;
  }

  if (msg.id !== state.activeRenderId) {
    return;
  }

  const meta = state.activeRenderMeta;
  state.renderInFlight = false;
  state.activeRenderMeta = null;

  if (msg.type === "error") {
    setProgress("idle");
    setStatus(`error: ${msg.message}`);
  } else if (msg.type === "rendered") {
    stopAnimation();
    // Atomically swap font, original source overlay, light/dark theme, and rendered content together
    if (meta?.font) {
      commitDisplayedFont(meta.font);
    }
    if (meta?.source) {
      commitDisplayedSource(meta.source);
    }
    if (meta) {
      el.canvasFrame.classList.toggle("light", meta.invert);
    }
    if (msg.isAnimated) {
      state.frames = msg.frames;
      state.paused = false;
      el.btnPlayPause.textContent = "Pause";
      el.animControls.classList.toggle("hidden", state.frames.length <= 1);
      showFrame(0);
      applyStageFit();
      scheduleNextFrame();
      const reuse = (msg.reuseRatio * 100).toFixed(1);
      setStatus(
        `${state.frames.length} frames · ${msg.elapsedMs.toFixed(0)}ms · ${meta?.layout || state.layout} · reuse ${reuse}%`
      );
    } else {
      state.frames = [];
      el.animControls.classList.add("hidden");
      el.stage.innerHTML = msg.content;
      applyStageFit();
      const layoutLabel = meta?.layout || state.layout;
      const colsLabel = meta?.cols ?? state.cols;
      const colorLabel = (meta ? meta.color : state.color)
        ? meta?.colorMode || state.colorMode
        : "monochrome";
      setStatus(`${msg.elapsedMs.toFixed(0)}ms · ${layoutLabel} · ${colsLabel} cols · ${colorLabel}`);
    }
    if (state.showingOriginal) {
      showOriginal(true);
    }
    if (!state.pendingRender) {
      setProgress("idle");
    }
  }

  if (state.pendingRender) {
    requestRender();
  }
};

function downloadFile(filename, content, mime) {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// Wire controls
document.querySelectorAll("[data-sample]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-sample]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    loadSample(btn.dataset.sample);
  });
});

el.imageInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  document.querySelectorAll("[data-sample]").forEach((b) => b.classList.remove("active"));
  const bytes = new Uint8Array(await file.arrayBuffer());
  applyImageBytes(bytes, file.name);
});

el.fontSelect.addEventListener("change", () => {
  loadBuiltinFont(el.fontSelect.value);
});

el.fontInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const bytes = new Uint8Array(await file.arrayBuffer());
  const cleanName = file.name.replace(/\.(ttf|otf)$/i, "");
  await applyFontBytes(bytes, cleanName, "sans-serif");
});

document.querySelectorAll("[data-layout]").forEach((btn) => {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    state.layout = btn.dataset.layout;
    updateLayoutButtons();
    requestRender();
  });
});

el.presetSelect.addEventListener("change", () => {
  state.preset = el.presetSelect.value;
  requestRender();
});

document.querySelectorAll("[data-color]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-color]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.color = btn.dataset.color === "true";
    syncControlStates();
    requestRender();
  });
});

document.querySelectorAll("[data-invert]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("[data-invert]").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    state.invert = btn.dataset.invert === "true";
    syncControlStates();
    requestRender();
  });
});

el.colorModeSelect.addEventListener("change", () => {
  state.colorMode = el.colorModeSelect.value;
  requestRender();
});

function bindSlider(input, display, key, decimals = 2) {
  const formatVal = (v) => (decimals === 0 ? String(Math.round(v)) : v.toFixed(decimals));
  input.addEventListener("input", () => {
    display.textContent = formatVal(parseFloat(input.value));
  });
  input.addEventListener("change", () => {
    const v = parseFloat(input.value);
    state[key] = decimals === 0 ? Math.round(v) : v;
    display.textContent = formatVal(v);
    requestRender();
  });
}

bindSlider(el.colsRange, el.colsVal, "cols", 0);
bindSlider(el.gammaRange, el.gammaVal, "gamma", 2);
bindSlider(el.sharpenRange, el.sharpenVal, "sharpen", 2);
bindSlider(el.ditherRange, el.ditherVal, "dither", 2);
bindSlider(el.repeatRange, el.repeatVal, "repeatPenalty", 2);
bindSlider(el.tempRange, el.tempVal, "temp", 2);
bindSlider(el.kernRange, el.kernVal, "kernThreshold", 2);
bindSlider(el.temporalRange, el.temporalVal, "temporalThreshold", 3);

// Playback & stage tools
el.btnPlayPause.addEventListener("click", () => {
  state.paused = !state.paused;
  el.btnPlayPause.textContent = state.paused ? "Play" : "Pause";
  if (state.paused) stopAnimation();
  else scheduleNextFrame();
});

window.addEventListener("keydown", (e) => {
  if (e.code === "Space" && state.frames.length > 1 && e.target === document.body) {
    e.preventDefault();
    el.btnPlayPause.click();
  }
});

el.btnFit.addEventListener("click", () => {
  state.fitMode = !state.fitMode;
  el.btnFit.classList.toggle("active", state.fitMode);
  el.btnFit.textContent = state.fitMode ? "Fit" : "100%";
  applyStageFit();
});

const showOriginal = (show) => {
  state.showingOriginal = show;
  el.btnCompare.classList.toggle("active", show);
  if (!show) {
    el.originalOverlay.classList.add("hidden");
    el.originalCanvas.classList.add("hidden");
    return;
  }
  if (
    state.frames.length > 0 &&
    state.displayedSource?.sourceFrames &&
    drawOriginalFrame(state.frameIndex)
  ) {
    el.originalOverlay.classList.add("hidden");
    el.originalCanvas.classList.remove("hidden");
  } else {
    el.originalCanvas.classList.add("hidden");
    el.originalOverlay.classList.remove("hidden");
  }
};
el.btnCompare.addEventListener("pointerdown", () => showOriginal(true));
window.addEventListener("pointerup", () => showOriginal(false));
el.btnCompare.addEventListener("pointerleave", () => showOriginal(false));

window.addEventListener("resize", () => {
  if (state.fitMode) applyStageFit();
});

// Export actions
el.btnCopy.addEventListener("click", async () => {
  const prev = el.btnCopy.textContent;
  try {
    el.btnCopy.textContent = "...";
    const res = await requestExport("txt");
    await navigator.clipboard.writeText(res.content);
    el.btnCopy.textContent = "Copied";
  } catch (err) {
    el.btnCopy.textContent = "Failed";
    setStatus(`copy failed: ${err.message}`);
  } finally {
    setTimeout(() => {
      el.btnCopy.textContent = prev;
    }, 1200);
  }
});

el.btnDlTxt.addEventListener("click", async () => {
  try {
    setStatus("exporting txt...");
    const res = await requestExport("txt");
    const base = state.imageName.replace(/\.[^.]+$/, "");
    downloadFile(`${base}_libaaa.txt`, res.content, "text/plain;charset=utf-8");
    setStatus("exported txt");
  } catch (err) {
    setStatus(`export failed: ${err.message}`);
  }
});

el.btnDlHtml.addEventListener("click", async () => {
  try {
    setStatus("exporting self-contained html...");
    const res = await requestExport("html");
    const base = state.imageName.replace(/\.[^.]+$/, "");
    const doc = res.isAnimated ? res.htmlDoc : res.content;
    downloadFile(`${base}_libaaa.html`, doc, "text/html;charset=utf-8");
    setStatus("exported html");
  } catch (err) {
    setStatus(`export failed: ${err.message}`);
  }
});

// Global drag-and-drop for images & fonts
let dragDepth = 0;
window.addEventListener("dragenter", (e) => {
  e.preventDefault();
  dragDepth += 1;
  el.dropHint.classList.remove("hidden");
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("dragleave", (e) => {
  e.preventDefault();
  dragDepth = Math.max(0, dragDepth - 1);
  if (dragDepth === 0) el.dropHint.classList.add("hidden");
});
window.addEventListener("drop", async (e) => {
  e.preventDefault();
  dragDepth = 0;
  el.dropHint.classList.add("hidden");
  const file = e.dataTransfer?.files?.[0];
  if (!file) return;
  const bytes = new Uint8Array(await file.arrayBuffer());
  if (/\.(ttf|otf)$/i.test(file.name)) {
    const cleanName = file.name.replace(/\.(ttf|otf)$/i, "");
    await applyFontBytes(bytes, cleanName, "sans-serif");
  } else {
    document.querySelectorAll("[data-sample]").forEach((b) => b.classList.remove("active"));
    applyImageBytes(bytes, file.name);
  }
});

// Boot
syncControlStates();
Promise.all([loadBuiltinFont("inter"), loadSample("sample.png")]);
