import { Pipeline } from "./pipeline.js";
import { MOVEMENTS, SAMPLE_FPS } from "./face.js";
import { renderResults } from "./results.js";

const $ = (id) => document.getElementById(id);
const CLASSES = ["Anger", "Disgust", "Fear", "Happy", "Neutral", "Sad"];
const HISTORY_S = 20;
const video = $("video"), overlay = $("overlay"), stage = $("stage"), cover = $("cover");
const params = new URLSearchParams(location.search);

let pipeline = null, loading = null, stream = null, run = 0;
let history = [];               // {t, probs} with t in seconds of wall time
let neutral = null, faceVisible = false, blendNames = null;
const perf = { track: [], model: [], frames: [], reads: [] };

// ---------- static UI ----------
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const colorOf = (c) => `var(--${c.toLowerCase()})`;

const bars = CLASSES.map((c) => {
  const el = document.createElement("div");
  el.className = "bar";
  el.innerHTML = `<span>${c}</span><div class="rail"><div class="fill" style="background:${colorOf(c)}"></div></div><span class="num">–</span>`;
  $("bars").append(el);
  const li = document.createElement("li");
  li.innerHTML = `<i style="background:${colorOf(c)}"></i>${c}`;
  $("legend").append(li);
  return { fill: el.querySelector(".fill"), num: el.querySelector(".num") };
});
const moves = MOVEMENTS.map(([name]) => {
  const el = document.createElement("div");
  el.className = "bar";
  el.innerHTML = `<span>${name}</span><div class="rail"><div class="fill"></div></div>`;
  $("moves").append(el);
  return el.querySelector(".fill");
});

function setStatus(text) {
  cover.hidden = !text;
  $("status").textContent = text ?? "";
}

// ---------- readings ----------
function showProbs(probs) {
  let top = 0;
  probs.forEach((p, i) => {
    if (p > probs[top]) top = i;
    bars[i].fill.style.transform = `scaleX(${p})`;
    bars[i].num.textContent = Math.round(p * 100) + "%";
  });
  const sure = probs[top] >= pipeline.config.unsure_below;
  const second = probs.indexOf(Math.max(...probs.filter((_, i) => i !== top)));
  $("top").textContent = sure ? CLASSES[top] : "Unclear";
  $("topnote").textContent = sure
    ? probs[top] >= 0.95 ? "Nearly everyone would pick this" : `About ${Math.round(probs[top] * 10)} in 10 people would pick this`
    : `People would likely split between ${CLASSES[top].toLowerCase()} and ${CLASSES[second].toLowerCase()}`;
}

function showNoFace() {
  bars.forEach((b) => { b.fill.style.transform = "scaleX(0)"; b.num.textContent = "–"; });
  moves.forEach((m) => { m.style.transform = "scaleX(0)"; });
  $("top").textContent = "–";
  $("topnote").textContent = "No face in view";
  faceVisible = false;
}

function showMoves(blend) {
  faceVisible = true;
  const names = blendNames ??= pipeline.config.blendshapes;
  MOVEMENTS.forEach(([, parts], i) => {
    let v = 0;
    for (const p of parts) {
      const k = names.indexOf(p);
      const base = neutral ? neutral[k] : 0;
      v += Math.max(0, blend[k] - base) / Math.max(0.2, 1 - base) / parts.length;
    }
    moves[i].style.transform = `scaleX(${Math.min(1, v)})`;
  });
}

function drawOverlay(face) {
  const w = video.videoWidth, h = video.videoHeight;
  if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
  const g = overlay.getContext("2d");
  g.clearRect(0, 0, w, h);
  if (!face?.box) return;
  const [x0, y0, x1, y1] = face.box, u = Math.max(1, w / 640);
  g.strokeStyle = "rgba(255,255,255,.9)";
  g.lineWidth = 2 * u;
  const c = 18 * u;
  g.beginPath();
  for (const [x, y, dx, dy] of [[x0, y0, 1, 1], [x1, y0, -1, 1], [x0, y1, 1, -1], [x1, y1, -1, -1]]) {
    g.moveTo(x + dx * c, y); g.lineTo(x, y); g.lineTo(x, y + dy * c);
  }
  g.stroke();
  g.fillStyle = "rgba(255,255,255,.55)";
  for (let i = 0; i < face.points.length; i += 3) {
    const p = face.points[i];
    g.fillRect(p.x * w - u * 0.6, p.y * h - u * 0.6, u * 1.2, u * 1.2);
  }
}

function drawHistory(now) {
  const cv = $("history"), dpr = devicePixelRatio || 1;
  const w = cv.clientWidth, h = cv.clientHeight;
  if (cv.width !== Math.round(w * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const g = cv.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  history = history.filter((r) => now - r.t < HISTORY_S + 1);
  const x = (t) => w - ((now - t) / HISTORY_S) * w;
  // Split into runs, so time without a face stays blank instead of being interpolated.
  const runs = [];
  for (const r of history) {
    const cur = runs[runs.length - 1];
    if (cur && r.t - cur[cur.length - 1].t < 0.5) cur.push(r); else runs.push([r]);
  }
  for (const rs of runs) {
    if (rs.length < 2) continue;
    let lower = rs.map(() => 0);
    CLASSES.forEach((c, i) => {
      const upper = rs.map((r, k) => lower[k] + r.probs[i]);
      g.beginPath();
      rs.forEach((r, k) => g.lineTo(x(r.t), h - upper[k] * h));
      for (let k = rs.length - 1; k >= 0; k--) g.lineTo(x(rs[k].t), h - lower[k] * h);
      g.closePath();
      g.fillStyle = cssVar(`--${c.toLowerCase()}`);
      g.fill();
      if (i) {
        g.beginPath();
        rs.forEach((r, k) => g.lineTo(x(r.t), h - lower[k] * h));
        g.strokeStyle = cssVar("--surface");
        g.lineWidth = 1.5;
        g.stroke();
      }
      lower = upper;
    });
  }
}

const push = (a, v, n = 60) => { a.push(v); if (a.length > n) a.shift(); };
const median = (a) => a.length ? [...a].sort((p, q) => p - q)[a.length >> 1] : NaN;
const rate = (a) => a.length > 1 ? ((a.length - 1) * 1000) / (a[a.length - 1] - a[0]) : NaN;
function showPerf() {
  const f = (v, d, u) => (Number.isFinite(v) ? v.toFixed(d) + u : "–");
  $("p-fps").textContent = f(rate(perf.frames), 0, " fps");
  $("p-track").textContent = f(median(perf.track), 1, " ms");
  $("p-model").textContent = f(median(perf.model), 1, " ms");
  $("p-rate").textContent = f(rate(perf.reads), 1, " per second");
  $("p-backend").textContent = pipeline.backend === "webgpu" ? "Your GPU (WebGPU)" : "Your CPU (WebAssembly)";
}
setInterval(() => { if (pipeline && !video.paused) showPerf(); }, 500);

// ---------- live loop ----------
function loop(token) {
  let nextTick = 0, prev = -1;
  const step = () => {
    if (token !== run) return;
    schedule();
    if (video.readyState < 2 || video.paused || !video.videoWidth) return;
    const now = performance.now();
    if (video.currentTime < prev) pipeline.reset(); // the clip looped
    prev = video.currentTime;
    const face = pipeline.track(video, now);
    push(perf.track, face.ms);
    push(perf.frames, now);
    drawOverlay(face);
    if (face.box) {
      showMoves(face.blend);
      if (now >= nextTick && !pipeline.busy) {
        nextTick = Math.max(nextTick + 1000 / SAMPLE_FPS, now - 1000 / SAMPLE_FPS);
        pipeline.classify(video, face, now).then((r) => {
          if (token !== run) return;
          push(perf.model, r.cnnMs + r.headMs);
          push(perf.reads, performance.now());
          history.push({ t: now / 1000, probs: r.probs });
          showProbs(r.probs);
        }, fail);
      }
    } else {
      pipeline.reset();
      showNoFace();
    }
    drawHistory(now / 1000);
  };
  const schedule = () =>
    video.requestVideoFrameCallback ? video.requestVideoFrameCallback(step) : requestAnimationFrame(step);
  schedule();
}

function fail(e) {
  console.error(e);
  run++;
  stopSource();
  setStatus(`Something went wrong: ${e.message}. Reload the page to try again.`);
}

function stopSource() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  video.pause();
  video.srcObject = null;
  video.removeAttribute("src");
  $("camera").textContent = "Start camera";
}

function ready() {
  return loading ??= Pipeline.create({ prefer: params.get("backend"), onProgress: (m) => setStatus(m + "…") })
    .then((p) => (pipeline = p))
    .catch((e) => { loading = null; throw e; });
}

function setNeutral(ref, note) {
  neutral = ref ? ref.subarray(pipeline.config.feat_dim) : null;
  $("neutralnote").textContent = note;
}

async function start(attach, mirror, sampleRef = null) {
  const token = ++run;
  $("neutral").disabled = true;
  stopSource();
  drawOverlay(null);
  try {
    await ready();
    if (token !== run) return;
    setStatus("Starting video…");
    await attach();
    if (token !== run) return;
    await video.play();
  } catch (e) {
    if (token !== run) return;
    stopSource();
    const denied = e.name === "NotAllowedError", none = e.name === "NotFoundError";
    if (denied) setStatus("Camera access is blocked. Allow it in the browser's address bar, or play a sample clip.");
    else if (none) setStatus("No camera found. Play a sample clip or open a video instead.");
    else if (e.name === "NotReadableError") setStatus("Another app is using the camera. Close it, then try again.");
    else setStatus(`Could not start: ${e.message}`);
    return;
  }
  stage.classList.toggle("mirror", mirror);
  stage.style.aspectRatio = `${video.videoWidth} / ${video.videoHeight}`;
  pipeline.reset();
  history = [];
  for (const a of Object.values(perf)) a.length = 0;
  pipeline.setReference(sampleRef);
  setNeutral(sampleRef, sampleRef
    ? "Calibrated with a separate neutral clip of this actor."
    : "Not calibrated. Readings are more accurate once the demo knows your neutral face.");
  $("neutral").disabled = Boolean(sampleRef);
  setStatus(null);
  loop(token);
}

$("camera").onclick = () => {
  if (stream) { run++; stopSource(); drawOverlay(null); showNoFace(); $("topnote").textContent = "Camera stopped"; setStatus("Camera stopped."); return; }
  $("sample").value = "";
  start(async () => {
    if (!navigator.mediaDevices) throw new Error("this page needs HTTPS or localhost to use the camera");
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480, facingMode: "user" }, audio: false });
    video.loop = false;
    video.srcObject = stream;
    $("camera").textContent = "Stop camera";
  }, true);
};
const playUrl = (u, ref) => start(async () => { video.loop = true; video.src = u; await new Promise((res, rej) => { video.onloadeddata = res; video.onerror = () => rej(new Error("this browser cannot play that video")); }); }, false, ref);
let samples = [];
$("sample").onchange = async (e) => {
  const s = samples.find((x) => x.file === e.target.value);
  if (!s) return;
  const buf = await (await fetch("samples/" + s.neutral)).arrayBuffer();
  playUrl("samples/" + s.file, new Float32Array(buf));
};
$("file").onchange = (e) => {
  const f = e.target.files[0];
  if (f) { $("sample").value = ""; playUrl(URL.createObjectURL(f)); }
  e.target.value = "";
};
$("neutral").onclick = async () => {
  const token = run, note = $("neutralnote");
  $("neutral").disabled = true;
  for (const s of [2, 1]) {
    note.textContent = `Relax your face and look at the camera… ${s}`;
    await new Promise((r) => setTimeout(r, 1100));
    if (token !== run) return;
  }
  const ref = faceVisible ? await pipeline.calibrate() : null;
  if (token !== run) return;
  if (ref) setNeutral(ref, "Calibrated to your neutral face. Do it again if you move or the light changes.");
  else note.textContent = "Your face was not in view for long enough. Try again.";
  $("neutral").disabled = false;
};

fetch("samples/samples.json").then((r) => (r.ok ? r.json() : [])).then((list) => {
  samples = list;
  for (const s of list) $("sample").append(new Option(s.label, s.file));
}).catch(() => {});
renderResults($("results")).catch((e) => console.warn("No results yet", e));

window.demo = { ready, get pipeline() { return pipeline; }, perf }; // used by tests/
