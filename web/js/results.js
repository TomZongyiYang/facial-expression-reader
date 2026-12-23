// Fills the "How well does it work" section from results.json. Every number on the
// page comes from that file, so the page cannot drift from the evaluation.
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
const ci = (m) => `${pct(m.mean)} <span class="note">(${(m.lo * 100).toFixed(1)}–${(m.hi * 100).toFixed(1)})</span>`;

function speed(r) {
  const gpu = r.browser?.live.find((x) => x.backend === "webgpu"), cpu = r.browser?.live.find((x) => x.backend === "wasm");
  if (!gpu || !cpu || !r.vlm_latency) return "";
  return `<h3>Speed</h3>
    <p>On an RTX 3080 laptop, one reading takes ${gpu.model_ms.p50.toFixed(0)} ms on the GPU, so the demo keeps up with
      ${gpu.video_fps.toFixed(0)} fps video and gives ${gpu.readings_per_s.toFixed(0)} readings a second. On the CPU alone it gives
      ${cpu.readings_per_s.toFixed(0)}. Qwen3-VL-4B needs ${r.vlm_latency.p50.toFixed(0)} ms for one answer on the same machine,
      outside the browser.</p>`;
}

export async function renderResults(root) {
  const res = await fetch("results.json");
  if (!res.ok) return;
  const r = await res.json();
  const m = r.methods, h = r.human;
  const row = (name, x, cls = "") =>
    `<tr class="${cls}"><td>${name}</td><td>${ci(x.acc_intended)}</td><td>${ci(x.acc_majority)}</td><td>${ci(x.tv_votes)}</td></tr>`;
  const sub = r.vlm_subset;
  root.innerHTML = `
    <h2>How well it works</h2>
    <p>Tested on ${r.n_clips.toLocaleString("en")} clips of ${r.n_actors} actors from
      <a href="https://github.com/CheyneyComputerScience/CREMA-D">CREMA-D</a>. Every actor was scored by a model that had never seen them.
      Each clip was labelled by about 10 people who saw the face without sound.</p>
    <div class="scroll"><table>
      <thead><tr><th>All clips</th><th>Matches the emotion the actor was asked to show</th><th>Matches the raters' majority</th><th>Share of votes misplaced (lower is better)</th></tr></thead>
      <tbody>
        ${row("Pretrained CNN, no training here", m.pretrained)}
        ${row("This demo, not calibrated", m.tcn, "ours")}
        ${row("This demo, calibrated to the person's neutral face", m["tcn+cal"], "ours")}
        <tr><td>One human rater</td><td>${ci(h.one_rater_intended)}</td><td>${ci(h.one_rater_majority)}</td><td>–</td></tr>
      </tbody></table></div>
    ${sub ? `<div class="scroll"><table style="margin-top:24px">
      <thead><tr><th>Same ${sub.n_clips} clips for both</th><th>Matches the emotion the actor was asked to show</th><th>Matches the raters' majority</th><th>Share of votes misplaced (lower is better)</th></tr></thead>
      <tbody>
        ${row("Qwen3-VL-4B, no training here", sub.methods.qwen3_vl_4b)}
        ${row("This demo, not calibrated", sub.methods.tcn, "ours")}
        ${row("This demo, calibrated", sub.methods["tcn+cal"], "ours")}
      </tbody></table></div>` : ""}
    <p class="note">Brackets show 95% intervals across actors. The human raters and Qwen3-VL did not get to see a neutral clip first, so compare them with the uncalibrated row.</p>
    ${speed(r)}
    <h3>What it cannot do</h3>
    <ul>
      <li>It reads the face, not the feeling. People smile when they are upset.</li>
      <li>It learned from actors in front of a plain background. Expect it to do worse on everyday faces, and accuracy on webcams has not been measured.</li>
      <li>It knows six labels. Surprise and contempt are not among them.</li>
      <li>Facial movements are estimates from a face-mesh model, not certified action unit scores.</li>
      <li>Do not use it to judge people, for example in hiring, school or health care.</li>
    </ul>
    <p class="note">Face tracking by MediaPipe, image features by EmotiEffLib. Trained on CREMA-D (Open Database License). Research demo, not for commercial use.</p>`;
  root.hidden = false;
}
