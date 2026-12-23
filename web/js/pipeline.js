// Video in, expression distribution out. No UI code here.
import { FaceLandmarker } from "../vendor/mediapipe/vision_bundle.mjs";
import { SAMPLE_FPS, cropBox, blendVector } from "./face.js";

const url = (p) => new URL(p, import.meta.url).href;

/**
 * Fetch the large files into the browser cache while reporting progress. The libraries
 * then load them from there. Sizes come from config.json, because a compressed response
 * does not reveal how many bytes will arrive.
 */
async function download(sizes, useGpu, onProgress) {
  const files = Object.entries(sizes).filter(([f]) => !f.includes("/ort/") || f.includes("asyncify") === useGpu);
  const total = files.reduce((n, [, size]) => n + size, 0);
  let done = 0;
  await Promise.all(files.map(async ([file]) => {
    const res = await fetch(url("../" + file));
    if (!res.ok) throw new Error(`could not download ${file} (HTTP ${res.status})`);
    const reader = res.body.getReader();
    for (;;) {
      const { done: end, value } = await reader.read();
      if (end) break;
      done += value.length;
      onProgress(Math.min(99, Math.round((done / total) * 100)));
    }
  }));
}

export class Pipeline {
  /** `prefer`: "wasm" forces the CPU backend; anything else tries WebGPU first. */
  static async create({ prefer, onProgress = () => {} } = {}) {
    const p = new Pipeline();
    const { downloads } = await (await fetch(url("../models/config.json"))).json();
    const useGpu = prefer !== "wasm" && Boolean(await navigator.gpu?.requestAdapter().catch(() => null));
    onProgress("Downloading the models, 0%");
    await download(downloads, useGpu, (p) => onProgress(`Downloading the models, ${p}%`));
    onProgress("Starting the expression model");
    p.worker = new Worker(url("./worker.js"), { type: "module" });
    p.pending = new Map();
    const ready = new Promise((resolve, reject) => {
      p.worker.onmessage = ({ data }) => {
        if (data.type === "ready") resolve(data);
        else if (data.type === "calibrated") p.onCalibrated?.(data.ref);
        else if (data.type === "error") {
          reject(new Error(data.message));
          for (const { reject: r } of p.pending.values()) r(new Error(data.message));
          p.pending.clear();
        } else if (data.type === "result") {
          p.pending.get(data.id)?.resolve(data);
          p.pending.delete(data.id);
        }
      };
      p.worker.onerror = (e) => reject(new Error(e.message || "The model worker failed to start"));
    });
    p.worker.postMessage({ type: "init", prefer: useGpu ? prefer : "wasm" });
    const { backend, config } = await ready;
    p.backend = backend;
    p.config = config;

    onProgress("Starting the face tracker");
    const fileset = {
      wasmLoaderPath: url("../vendor/mediapipe/wasm/vision_wasm_internal.js"),
      wasmBinaryPath: url("../vendor/mediapipe/wasm/vision_wasm_internal.wasm"),
    };
    const make = (delegate) =>
      FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: url("../models/face_landmarker.task"), delegate },
        runningMode: "VIDEO",
        numFaces: 1,
        outputFaceBlendshapes: true,
      });
    p.makeLandmarker = async () => {
      if (prefer === "wasm") return make("CPU");
      try { return await make("GPU"); } catch { return make("CPU"); }
    };
    p.landmarker = await p.makeLandmarker();

    const s = config.input_size;
    p.canvas = new OffscreenCanvas(s, s);
    p.ctx = p.canvas.getContext("2d", { willReadFrequently: true });
    p.ctx.imageSmoothingQuality = "low"; // bilinear, like cv2.INTER_LINEAR in training
    p.clock = 0;
    p.nextId = 0;
    p.lastTick = null;
    return p;
  }

  /** Forget everything about the previous video. */
  reset() {
    this.lastTick = null;
    this.worker.postMessage({ type: "reset" });
  }

  /** Neutral features to compare against; null goes back to the average neutral face. */
  setReference(ref) {
    this.worker.postMessage({ type: "reference", ref });
  }

  /** Take the last two seconds as neutral. Resolves to the reference, or null if no face was held. */
  calibrate() {
    return new Promise((resolve) => {
      this.onCalibrated = resolve;
      this.worker.postMessage({ type: "calibrate" });
    });
  }

  /** Track the face in the current video frame. `tMs` may restart; the tracker's clock may not. */
  track(video, tMs) {
    const dt = this.lastT == null || tMs <= this.lastT ? 1 : tMs - this.lastT;
    this.lastT = tMs;
    this.clock += Math.max(1, dt);
    const t0 = performance.now();
    const r = this.landmarker.detectForVideo(video, this.clock);
    const ms = performance.now() - t0;
    const points = r.faceLandmarks[0];
    if (!points) return { ms };
    const box = cropBox(points, video.videoWidth, video.videoHeight);
    if (box[2] - box[0] < 16 || box[3] - box[1] < 16) return { ms };
    return { ms, points, box, blend: blendVector(r.faceBlendshapes[0].categories) };
  }

  get busy() { return this.pending.size > 0; }

  /** Classify a tracked face. Call at 15 Hz; late calls are padded, not dropped. */
  classify(video, face, tMs) {
    const tick = Math.round((tMs / 1000) * SAMPLE_FPS);
    const missed = this.lastTick == null ? 0 : Math.max(0, tick - this.lastTick - 1);
    this.lastTick = tick;
    const s = this.config.input_size, [x0, y0, x1, y1] = face.box;
    this.ctx.drawImage(video, x0, y0, x1 - x0, y1 - y0, 0, 0, s, s);
    const { data } = this.ctx.getImageData(0, 0, s, s);
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ type: "frame", id, t: tMs, rgba: data, blend: face.blend, missed }, [data.buffer]);
    });
  }

  /**
   * Step through a clip frame by frame instead of in real time. Same code path as
   * the live demo, but repeatable, so tests can compare it with the Python pipeline.
   */
  async analyseClip(src, { maxSeconds = 20, reference = null } = {}) {
    // Load the whole file first: seeking silently fails on servers without range requests.
    const blob = URL.createObjectURL(await (await fetch(src)).blob());
    const video = Object.assign(document.createElement("video"), { muted: true, src: blob, preload: "auto" });
    await new Promise((res, rej) => { video.onloadeddata = res; video.onerror = () => rej(new Error("Cannot decode " + src)); });
    this.reset();
    this.setReference(reference);
    this.landmarker.close();
    this.landmarker = await this.makeLandmarker();
    this.lastT = null;
    const rows = [];
    const end = Math.min(video.duration, maxSeconds);
    for (let k = 0; k / SAMPLE_FPS < end - 0.02; k++) {
      const t = k / SAMPLE_FPS;
      await new Promise((res) => { video.onseeked = res; video.currentTime = t + 0.004; });
      const face = this.track(video, t * 1000);
      if (!face.box) continue;
      const r = await this.classify(video, face, t * 1000);
      rows.push({ t, probs: r.probs, blend: Array.from(face.blend), trackMs: face.ms, cnnMs: r.cnnMs, headMs: r.headMs });
    }
    this.reset();
    URL.revokeObjectURL(blob);
    return rows;
  }
}
