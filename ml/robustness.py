"""How the shipped model copes with worse video, on actors it never saw.

Webcam footage has no ground truth here, so this damages the held-out CREMA-D
clips in controlled ways instead and reruns the whole pipeline, face tracking
included. Each actor gets a neutral reference filmed under the same conditions, as a
user would record it. Output: reports/robustness.json
"""
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "3")

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

import extract as E
import face as F

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "web" / "models" / "config.json").read_text())
CLASSES = CFG["classes"]
PER_CLASS = 25


def dark(f):
    x = (f / 255.0) ** 1.4 * 0.35
    noise = np.random.default_rng(int(f[0, 0, 0])).normal(0, 0.02, f.shape)
    return (np.clip(x + noise, 0, 1) * 255).astype(np.uint8)


def lowres(f):
    h, w = f.shape[:2]
    return cv2.resize(cv2.resize(f, (w // 4, h // 4), interpolation=cv2.INTER_AREA), (w, h))


def blur(f):
    return cv2.GaussianBlur(f, (0, 0), 3)


def side_light(f):
    ramp = np.linspace(0.15, 1.3, f.shape[1])[None, :, None]
    return np.clip(f * ramp, 0, 255).astype(np.uint8)


def tilt(f):
    h, w = f.shape[:2]
    return cv2.warpAffine(f, cv2.getRotationMatrix2D((w / 2, h / 2), 20, 1), (w, h))


def far(f):
    h, w = f.shape[:2]
    out = np.full_like(f, 110)
    s = cv2.resize(f, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    out[h // 4 : h // 4 + h // 2, w // 4 : w // 4 + w // 2] = s
    return out


CONDITIONS = {
    "Original clip": None, "Dim and noisy": dark, "Low resolution (120x90)": lowres, "Out of focus": blur,
    "Light from one side": side_light, "Head tilted 20 degrees": tilt, "Twice as far away": far,
}


def job(args):
    clip, cond = args
    return cond, *E.process_clip(clip, CONDITIONS[cond])


_sessions = {}


def features(big, blend):
    """Per-frame rows from the same ONNX file the browser uses."""
    if not _sessions:
        for k in ("backbone", "head"):
            _sessions[k] = ort.InferenceSession(str(ROOT / "web" / "models" / f"{k}.onnx"), providers=["CPUExecutionProvider"])
    f = np.stack([_sessions["backbone"].run(None, {"input": F.normalise(c[None], CFG["backbone"])})[0][0] for c in big])
    return np.concatenate([f, blend], 1).astype(np.float32)


def average_neutral():
    return np.fromfile(ROOT / "web" / "models" / "neutral.bin", "<f4")


def predict(x, ref=None):
    """Same buffering as the browser. `ref`: neutral features, or None for the average face."""
    ref = average_neutral() if ref is None else ref.astype(np.float32)
    W = CFG["window"]
    x = np.concatenate([np.repeat(x[:1], W - 1, 0), x])
    out = np.stack([_sessions["head"].run(None, {"input": x[None, i : i + W], "ref": ref[None]})[0].reshape(-1)
                    for i in range(len(x) - W + 1)])
    e = np.exp(out - out.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def reference_clips():
    return {int(a): c for a, c in json.loads((ROOT / "data" / "held_out_refs.json").read_text()).items()}


def held_out_clips(per_class=PER_CLASS, seed=0):
    df = pd.read_csv(ROOT / "data" / "labels.csv")
    df = df[df.actor.isin(CFG["held_out_actors"]) & ~df["clip"].isin(reference_clips().values())]
    return pd.concat([g.sample(min(per_class, len(g)), random_state=seed) for _, g in df.groupby("intended")])


def boot_ci(v, groups, n=2000):
    """Resamples clips within actor: six actors are too few to resample actors."""
    rng = np.random.default_rng(0)
    ids = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    b = [np.concatenate([v[rng.choice(i, len(i))] for i in ids]).mean() for _ in range(n)]
    return {"mean": float(v.mean()), "lo": float(np.quantile(b, 0.025)), "hi": float(np.quantile(b, 0.975))}


def main():
    df = held_out_clips().set_index("clip")
    V = df[[f"votes_{c}" for c in CLASSES]].to_numpy(float)
    share = pd.DataFrame(V / V.sum(1, keepdims=True), index=df.index)
    refs = reference_clips()
    jobs = [(c, k) for k in CONDITIONS for c in [*refs.values(), *df.index]]
    rows, face = {}, {}
    with Pool(6) as pool:
        for cond, clip, big, _, blend, sampled in pool.imap_unordered(job, jobs, chunksize=4):
            face[cond, clip] = len(big) / max(1, sampled)
            rows[cond, clip] = features(big, blend) if len(big) else None
    rec = []
    for cond in CONDITIONS:
        for clip in df.index:
            x, ref = rows[cond, clip], rows[cond, refs[df.actor[clip]]]
            r = {"cond": cond, "clip": clip, "actor": df.actor[clip], "face_rate": face[cond, clip]}
            for mode, base in (("cal", None if ref is None else ref.mean(0)), ("avg", None)):
                p = predict(x, base).mean(0) if x is not None else None
                r[f"ok_{mode}"] = float(p is not None and p.argmax() == df.intended[clip])
                r[f"tv_{mode}"] = 1.0 if p is None else 0.5 * np.abs(p - share.loc[clip].to_numpy()).sum()
            rec.append(r)
    r = pd.DataFrame(rec)
    r.to_csv(ROOT / "data" / "robustness_clips.csv", index=False)
    out = []
    for cond in CONDITIONS:
        g = r[r.cond == cond]
        out.append({"condition": cond, "n_clips": len(g), "face_found": float(g.face_rate.mean()),
                    **{f"acc_{m}": boot_ci(g[f"ok_{m}"].to_numpy(), g.actor.to_numpy()) for m in ("cal", "avg")},
                    "tv_cal": float(g.tv_cal.mean()), "tv_avg": float(g.tv_avg.mean())})
        o = out[-1]
        print(f"{cond:26s} calibrated {o['acc_cal']['mean']:.3f} [{o['acc_cal']['lo']:.3f}, {o['acc_cal']['hi']:.3f}]  "
              f"not {o['acc_avg']['mean']:.3f}  TV {o['tv_cal']:.3f}/{o['tv_avg']:.3f}  face found {o['face_found']:.3f}")
    (ROOT / "reports" / "robustness.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
