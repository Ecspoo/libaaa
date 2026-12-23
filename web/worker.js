import init, { decode_source_frames, WasmEngine } from "./pkg/libaaa_wasm.js";

let wasmReady = false;
let engine = null;

async function ensureInit() {
  if (!wasmReady) {
    await init();
    wasmReady = true;
  }
}

function extractPreBody(htmlDoc) {
  const startTag = "<pre>";
  const start = htmlDoc.indexOf(startTag);
  const end = htmlDoc.lastIndexOf("</pre>");
  if (start === -1 || end === -1 || end <= start) {
    return htmlDoc;
  }
  return htmlDoc.slice(start + startTag.length, end);
}

self.onmessage = async (event) => {
  const msg = event.data;
  try {
    await ensureInit();

    if (msg.type === "setFont") {
      if (engine) {
        engine.free();
        engine = null;
      }
      const bytes = new Uint8Array(msg.fontBytes);
      engine = new WasmEngine(bytes);
      const isMonospace = engine.is_monospace();
      self.postMessage({ type: "fontReady", id: msg.id, isMonospace });
      return;
    }

    if (msg.type === "decodeSourceFrames") {
      const bytes = new Uint8Array(msg.imageBytes);
      const decoded = decode_source_frames(bytes, msg.maxDim || 512);
      try {
        const width = decoded.width();
        const height = decoded.height();
        const count = decoded.frame_count();
        const frames = [];
        const transfer = [];
        for (let i = 0; i < count; i += 1) {
          const rgba = decoded.frame_rgba(i);
          if (rgba) {
            frames.push(rgba.buffer);
            transfer.push(rgba.buffer);
          }
        }
        self.postMessage(
          { type: "sourceFrames", id: msg.id, width, height, frames },
          transfer
        );
      } finally {
        decoded.free();
      }
      return;
    }

    if (msg.type === "render") {
      if (!engine) {
        throw new Error("font engine is not initialized");
      }
      const t0 = performance.now();
      const imageBytes = new Uint8Array(msg.imageBytes);
      const o = msg.opts;
      const seed = typeof o.seed === "number" ? BigInt(o.seed) : undefined;

      let lastReportTime = 0;
      let lastReportVal = -1;
      const onProgress = msg.forExport
        ? undefined
        : (p) => {
            const clamped = Math.max(0, Math.min(1, Number(p) || 0));
            const now = performance.now();
            if (
              clamped >= 1 ||
              lastReportVal < 0 ||
              clamped - lastReportVal >= 0.02 ||
              now - lastReportTime >= 24
            ) {
              lastReportVal = clamped;
              lastReportTime = now;
              self.postMessage({ type: "progress", id: msg.id, progress: clamped });
            }
          };

      if (msg.isAnimated) {
        const anim = engine.render_animation(
          imageBytes,
          o.cols,
          o.sizePt,
          o.dpi,
          o.topK,
          o.temp,
          o.color,
          o.html,
          o.preset,
          o.layout,
          o.colorMode,
          o.invert,
          o.gamma,
          o.sharpen,
          o.dither,
          o.repeatPenalty,
          o.kernThreshold,
          o.embedFont,
          o.fontName,
          seed,
          o.temporalThreshold,
          true,
          undefined,
          onProgress
        );
        try {
          const count = anim.frame_count();
          const frames = [];
          for (let i = 0; i < count; i += 1) {
            frames.push({
              body: anim.frame_body(i) || "",
              delayMs: anim.frame_delay_ms(i),
            });
          }
          const htmlDoc = o.embedFont ? anim.html() : null;
          const reuseRatio = anim.temporal_reuse_ratio();
          const elapsedMs = performance.now() - t0;
          self.postMessage({
            type: "rendered",
            id: msg.id,
            forExport: Boolean(msg.forExport),
            exportKind: msg.exportKind || null,
            isAnimated: true,
            frames,
            htmlDoc,
            reuseRatio,
            elapsedMs,
          });
        } finally {
          anim.free();
        }
        return;
      }

      const raw = engine.render_with_options(
        imageBytes,
        o.cols,
        o.sizePt,
        o.dpi,
        o.topK,
        o.temp,
        o.color,
        o.html,
        o.preset,
        o.layout,
        o.colorMode,
        o.invert,
        o.gamma,
        o.sharpen,
        o.dither,
        o.repeatPenalty,
        o.kernThreshold,
        o.embedFont,
        o.fontName,
        seed,
        onProgress
      );
      const elapsedMs = performance.now() - t0;
      const body = o.html && !msg.forExport ? extractPreBody(raw) : raw;
      self.postMessage({
        type: "rendered",
        id: msg.id,
        forExport: Boolean(msg.forExport),
        exportKind: msg.exportKind || null,
        isAnimated: false,
        content: body,
        elapsedMs,
      });
    }
  } catch (err) {
    self.postMessage({
      type: "error",
      id: msg.id,
      forExport: Boolean(msg.forExport),
      message: String(err),
    });
  }
};
