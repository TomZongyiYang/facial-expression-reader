// Fills the evaluation section from results.json. Every number on the
// page comes from that file, so the page cannot drift from the evaluation.
const pct = (v, d = 1) => (v * 100).toFixed(d) + "%";
const ci = (m) => `${pct(m.mean)} <span class="note">(${(m.lo * 100).toFixed(1)}–${(m.hi * 100).toFixed(1)})</span>`;

function speed(r) {
  const gpu = r.browser?.live.find((x) => x.backend === "webgpu"), cpu = r.browser?.live.find((x) => x.backend === "wasm");
  if (!gpu || !cpu || !r.vlm_latency) return "";
  return `<h3>Speed</h3>
    <p>On an RTX 3080 laptop, one reading takes ${gpu.model_ms.p50.toFixed(0)} ms on the GPU, so the app keeps up with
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
    <h2>Evaluation</h2>
    <p>This model was tested on ${r.n_clips.toLocaleString("en")} clips of ${r.n_actors} actors from
      <a href="https://github.com/CheyneyComputerScience/CREMA-D">CREMA-D</a>. Every actor was scored by a model that had never seen them.
      Each clip was labelled by about 10 people who saw the face without sound.</p>
    <div class="scroll"><table>
      <thead><tr><th>All clips</th><th>Matches the emotion the actor was asked to show</th><th>Matches the raters' majority</th><th>Share of votes misplaced (lower is better)</th></tr></thead>
      <tbody>
        ${row("Pretrained CNN, not trained on this data", m.pretrained)}
        ${row("This model, not calibrated", m.tcn, "ours")}
        ${row("This model, calibrated to the person's neutral face", m["tcn+cal"], "ours")}
        <tr><td>One human rater</td><td>${ci(h.one_rater_intended)}</td><td>${ci(h.one_rater_majority)}</td><td>–</td></tr>
      </tbody></table></div>
    ${sub ? `<div class="scroll"><table style="margin-top:24px">
      <thead><tr><th>Subset of ${sub.n_clips} clips</th><th>Matches the emotion the actor was asked to show</th><th>Matches the raters' majority</th><th>Share of votes misplaced (lower is better)</th></tr></thead>
      <tbody>
        ${row("Qwen3-VL-4B, not trained on this data", sub.methods.qwen3_vl_4b)}
        ${row("This model, not calibrated", sub.methods.tcn, "ours")}
        ${row("This model, calibrated", sub.methods["tcn+cal"], "ours")}
      </tbody></table></div>` : ""}
    <p class="note">Brackets show 95% intervals across actors. The human raters and Qwen3-VL did not see a neutral reference, so the uncalibrated row is the fair comparison for both.</p>
    ${speed(r)}
    <h3>Limitations and responsible use</h3>
    <ul>
      <li>It describes how a face looks to others. It does not detect what a person feels.</li>
      <li>It was trained on actors filmed against a plain background. Accuracy on webcam video has not been measured and is likely to be lower.</li>
      <li>It covers six labels. Surprise and contempt are not included.</li>
      <li>Facial movement scores are estimates and are not equivalent to FACS action units.</li>
      <li>Accuracy varies between people. It should not be used to assess individuals, for example in hiring, education, health care or law enforcement.</li>
    </ul>
    <p class="note">Face tracking by MediaPipe, image features by EmotiEffLib. Trained on CREMA-D (Open Database License). The code is available under the MIT licence; the models and sample clips keep their own terms.</p>`;
  root.hidden = false;
}
