// Runs the CNN and the temporal head off the main thread, so video never stutters.
const VENDOR = new URL("../vendor/ort/", import.meta.url).href;
const MODELS = new URL("../models/", import.meta.url).href;

let ort, cfg, backbone, head, backend;
let ring = [];       // last `window` feature vectors, oldest first
let fresh = 0;       // 15 Hz ticks covered since the last reset
let average, ref;    // neutral reference: the training actors' average, and the one in use
let queue = Promise.resolve();

async function fetchModel(name) {
  const res = await fetch(MODELS + name);
  if (!res.ok) throw new Error(`Could not load ${name} (HTTP ${res.status})`);
  return new Uint8Array(await res.arrayBuffer());
}

async function init(prefer) {
  cfg = await (await fetch(MODELS + "config.json")).json();
  const [bb, hd, nt] = await Promise.all([cfg.backbone_file, cfg.head_file, "neutral.bin"].map(fetchModel));
  average = new Float32Array(nt.buffer);
  ref = average;
  const useGpu = prefer !== "wasm" && "gpu" in navigator && (await navigator.gpu.requestAdapter().catch(() => null));
  ort = await import(VENDOR + (useGpu ? "ort.webgpu.min.mjs" : "ort.wasm.min.mjs"));
  ort.env.wasm.wasmPaths = VENDOR;
  ort.env.wasm.numThreads = 1; // static hosts such as GitHub Pages cannot enable threads
  ort.env.logLevel = "error";
  backend = "wasm";
  if (useGpu) {
    try {
      backbone = await ort.InferenceSession.create(bb, { executionProviders: ["webgpu"] });
      backend = "webgpu";
    } catch (e) {
      console.warn("WebGPU failed, using WASM", e);
    }
  }
  backbone ??= await ort.InferenceSession.create(bb, { executionProviders: ["wasm"] });
  head = await ort.InferenceSession.create(hd, { executionProviders: ["wasm"] });
  // Warm up, so shader compilation does not land on the first real frame.
  const s = cfg.input_size;
  for (let i = 0; i < 3; i++) await infer(new Uint8ClampedArray(s * s * 4), new Float32Array(cfg.blend_dim), 0);
  reset();
  postMessage({ type: "ready", backend, config: cfg });
}

function reset() {
  ring = [];
  fresh = 0;
}

/** Use the last two seconds as this person's neutral face. Returns null if there is too little. */
function calibrate() {
  if (fresh < cfg.window / 2) return null;
  const rows = ring.slice(-Math.min(fresh, cfg.window));
  ref = new Float32Array(average.length);
  for (const r of rows) for (let i = 0; i < ref.length; i++) ref[i] += r[i] / rows.length;
  return ref;
}

function softmax(v) {
  const m = Math.max(...v);
  const e = Array.from(v, (x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

/** `missed`: 15 Hz ticks skipped since the last frame; repeated so time stays true. */
async function infer(rgba, blend, missed) {
  const t0 = performance.now();
  const s = cfg.input_size, n = s * s;
  const x = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    const mean = cfg.mean[c], std = cfg.std[c], off = c * n;
    for (let i = 0; i < n; i++) x[off + i] = (rgba[i * 4 + c] / 255 - mean) / std;
  }
  const out = await backbone.run({ input: new ort.Tensor("float32", x, [1, 3, s, s]) });
  const feat = out.features.data;
  const t1 = performance.now();

  const row = new Float32Array(cfg.feat_dim + cfg.blend_dim);
  row.set(feat, 0);
  row.set(blend, cfg.feat_dim);
  const W = cfg.window;
  if (!ring.length) ring = Array(W).fill(row); // same left padding as in training
  for (let i = 0; i <= Math.min(missed, W - 1); i++) ring.push(row);
  ring = ring.slice(-W);
  fresh += 1 + missed;
  const seq = new Float32Array(W * row.length);
  ring.forEach((r, i) => seq.set(r, i * row.length));
  const h = await head.run({
    input: new ort.Tensor("float32", seq, [1, W, row.length]),
    ref: new ort.Tensor("float32", ref, [1, ref.length]),
  });
  return { probs: softmax(h.logits.data), cnnMs: t1 - t0, headMs: performance.now() - t1 };
}

onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      if (data.type === "init") await init(data.prefer);
      else if (data.type === "reset") reset();
      else if (data.type === "reference") ref = data.ref ?? average;
      else if (data.type === "calibrate") postMessage({ type: "calibrated", ref: calibrate() });
      else if (data.type === "frame") {
        const r = await infer(data.rgba, data.blend, data.missed ?? 0);
        postMessage({ type: "result", id: data.id, t: data.t, ...r });
      }
    } catch (e) {
      postMessage({ type: "error", message: e.message ?? String(e) });
    }
  });
};
