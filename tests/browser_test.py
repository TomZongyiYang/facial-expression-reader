"""End-to-end checks in a real browser (the installed Edge, headless).

1. Same clips through the browser and through Python must give the same answer.
2. Live speed on a looping clip, on the GPU and on the CPU backend.
3. The camera path, with a recorded clip standing in for the webcam.
4. A blocked camera gives a useful message.
5. Nothing is requested from any other host.

    python serve.py               # in one terminal
    python tests/browser_test.py  # in another; writes reports/browser.json
"""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import extract as E
import robustness as R
from export import transcode

URL = "http://localhost:8765/"
TMP = ROOT / "web" / "_test"
GPU_ARGS = ["--enable-unsafe-webgpu", "--enable-gpu", "--use-angle=d3d11", "--ignore-gpu-blocklist"]
CLIPS_PER_CLASS = 6
LIVE_SECONDS = 12


def parity(page, df):
    """Calibrated and uncalibrated, clip by clip, in the browser and in Python."""
    refs = {}
    for actor, clip in R.reference_clips().items():
        _, big, _, blend, _ = E.process_clip(clip)
        refs[actor] = R.features(big, blend).mean(0)
    rows = []
    page.goto(URL)
    page.evaluate("demo.ready()")
    for clip, r in df.iterrows():
        ref = refs[r.actor] if len(rows) % 3 else None  # a third of the clips run uncalibrated
        web = page.evaluate("([u, r]) => demo.pipeline.analyseClip(u, {reference: r && Float32Array.from(r)})",
                            [f"_test/{clip}.mp4", None if ref is None else ref.tolist()])
        _, big, _, blend, _ = E.process_clip(clip, path=TMP / f"{clip}.mp4")
        py = R.predict(R.features(big, blend), ref)
        w = np.array([x["probs"] for x in web])
        rows.append({"clip": clip, "intended": int(r.intended), "web": w.mean(0), "py": py.mean(0),
                     "frames_web": len(w), "frames_py": len(py)})
    W, P = (np.stack([r[k] for r in rows]) for k in ("web", "py"))
    y = np.array([r["intended"] for r in rows])
    return {
        "n_clips": len(rows),
        "same_label": float((W.argmax(1) == P.argmax(1)).mean()),
        "mean_abs_diff": float(np.abs(W - P).mean()),
        "max_abs_diff": float(np.abs(W - P).max()),
        "acc_browser": float((W.argmax(1) == y).mean()),
        "acc_python": float((P.argmax(1) == y).mean()),
        "max_frame_count_gap": max(abs(r["frames_web"] - r["frames_py"]) for r in rows),
    }


def live(page, backend):
    page.goto(URL + f"?backend={backend}")
    page.wait_for_function("document.querySelectorAll('#sample option').length > 1")
    t0 = time.time()
    page.select_option("#sample", index=1)
    page.wait_for_function("document.getElementById('top').textContent !== '–'", timeout=60000)
    first = time.time() - t0
    page.wait_for_timeout(2000)
    page.evaluate("for (const a of Object.values(demo.perf)) a.length = 0")
    # Keep every sample instead of the UI's rolling 60.
    page.evaluate("""() => { window.log = {track: [], model: [], frames: [], reads: []};
        for (const k in log) { const a = demo.perf[k], p = a.push.bind(a); a.push = (v) => { log[k].push(v); return p(v); }; } }""")
    page.wait_for_timeout(LIVE_SECONDS * 1000)
    log = page.evaluate("log")
    span = lambda a: (a[-1] - a[0]) / 1000
    q = lambda a, p: float(np.percentile(a, p))
    return {
        "backend": page.evaluate("demo.pipeline.backend"),
        "seconds_to_first_reading": round(first, 1),
        "video_fps": (len(log["frames"]) - 1) / span(log["frames"]),
        "readings_per_s": (len(log["reads"]) - 1) / span(log["reads"]),
        "track_ms": {"p50": q(log["track"], 50), "p95": q(log["track"], 95)},
        "model_ms": {"p50": q(log["model"], 50), "p95": q(log["model"], 95)},
    }


def main():
    from playwright.sync_api import sync_playwright

    df = R.held_out_clips(CLIPS_PER_CLASS, seed=1).set_index("clip")
    TMP.mkdir(exist_ok=True)
    out = {}
    try:
        for clip in df.index:
            transcode(clip, TMP / f"{clip}.mp4")
        sample = json.loads((ROOT / "web" / "samples" / "samples.json").read_text())[3]
        import imageio_ffmpeg

        cam = ROOT / ".cache" / "tmp" / "camera.y4m"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i",
                        str(ROOT / "web" / "samples" / sample["file"]), "-vf", "scale=640:480", "-pix_fmt", "yuv420p", str(cam)], check=True)

        hosts, errors = set(), []

        def watch(page):
            page.on("request", lambda r: None if r.url.startswith(("blob:", "data:")) else hosts.add(r.url.split("/")[2]))
            page.on("pageerror", lambda e: errors.append(str(e)))
            return page

        with sync_playwright() as p:
            b = p.chromium.launch(channel="msedge", headless=True, args=GPU_ARGS)
            out["edge_version"] = b.version
            out["parity"] = parity(watch(b.new_page()), df)
            print("parity", out["parity"], flush=True)
            out["live"] = []
            for backend in ("webgpu", "wasm"):
                out["live"].append(live(watch(b.new_page()), backend))
                print("live", out["live"][-1], flush=True)
            page = watch(b.new_page())  # camera permission is denied by default here
            page.goto(URL)
            page.click("#camera")
            page.wait_for_function("/blocked|No camera/.test(document.getElementById('status').textContent)", timeout=60000)
            out["blocked_camera_message"] = page.inner_text("#status")
            b.close()

            b = p.chromium.launch(channel="msedge", headless=True, args=GPU_ARGS + [
                "--use-fake-device-for-media-stream", "--use-fake-ui-for-media-stream", f"--use-file-for-fake-video-capture={cam}"])
            page = watch(b.new_page())
            page.goto(URL)
            page.click("#camera")
            page.wait_for_function("document.getElementById('top').textContent !== '–'", timeout=60000)
            page.wait_for_timeout(4000)
            seen = [page.inner_text("#top") for _ in range(10) if page.wait_for_timeout(200) is None]
            page.click("#neutral")
            page.wait_for_function("/^Calibrated to/.test(document.getElementById('neutralnote').textContent)", timeout=10000)
            page.wait_for_timeout(3000)
            page.screenshot(path=str(ROOT / "reports" / "camera_test.png"))
            page.click("#camera")
            out["camera"] = {"clip_label": sample["label"], "labels_seen": sorted(set(seen)),
                             "mirrored": page.evaluate("document.getElementById('stage').classList.contains('mirror')"),
                             "stopped": page.inner_text("#status")}
            print("camera", out["camera"], flush=True)
            b.close()
        out["hosts_contacted"] = sorted(hosts)
        out["page_errors"] = errors
        print("hosts", out["hosts_contacted"], "errors", errors)
    finally:
        shutil.rmtree(TMP)
    (ROOT / "reports" / "browser.json").write_text(json.dumps(out, indent=1))
    assert out["hosts_contacted"] == ["localhost:8765"], out["hosts_contacted"]
    assert not errors, errors
    assert out["parity"]["same_label"] >= 0.9


if __name__ == "__main__":
    main()
