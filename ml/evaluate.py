"""Score every method and write reports/results.json (also copied to web/).

Confidence intervals resample actors, not clips: clips of one person are not
independent, and the question is how the model does on a new person.
"""
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from train import CLASSES, VOTES, load_features, load_labels

ROOT = Path(__file__).resolve().parents[1]
RNG_SEED, N_BOOT = 0, 2000
# EmotiEffLib order: Anger Contempt Disgust Fear Happiness Neutral Sadness Surprise
PRETRAINED_IDX = [0, 2, 3, 4, 5, 6]
METRICS = ["acc_intended", "acc_majority", "tv_votes"]


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def trailing_mean(p, mask, n=31):
    """Average of the last n frames: the simplest way to use the same 2 s of context."""
    out = np.zeros_like(p)
    for t in range(p.shape[1]):
        out[:, t] = p[:, max(0, t - n + 1) : t + 1].mean(1)
    return out * mask[..., None]


def per_clip(probs, df):
    """Per-clip scores for a (clips, 6) array of clip-level probabilities."""
    V = df[VOTES].to_numpy(float)
    share = V / V.sum(1, keepdims=True)
    top = V.max(1, keepdims=True)
    tie = (V == top).sum(1) > 1
    pred = probs.argmax(1)
    maj = np.where(tie, np.nan, pred == V.argmax(1))
    return pd.DataFrame({
        "acc_intended": (pred == df.intended.to_numpy()).astype(float),
        "acc_majority": maj,  # undefined where the raters themselves tie
        "tv_votes": 0.5 * np.abs(probs - share).sum(1),
    })


def summarise(scores, actors, boot):
    """Mean and 95% interval over actor resamples for each metric."""
    out = {}
    for m in scores.columns:
        v = scores[m].to_numpy(float)
        ok = ~np.isnan(v)
        s = np.bincount(actors[ok], v[ok], boot.shape[1])
        n = np.bincount(actors[ok], minlength=boot.shape[1])
        w = boot @ n
        b = (boot @ s)[w > 0] / w[w > 0]
        out[m] = {"mean": float(v[ok].mean()), "lo": float(np.quantile(b, 0.025)), "hi": float(np.quantile(b, 0.975))}
    return out


def human_reference(df):
    """How well one person does on the same clips, from the same ratings."""
    V = df[VOTES].to_numpy(float)
    n = V.sum(1)
    rows = np.arange(len(V))
    single = V[rows, df.intended] / n
    top = V.max(1, keepdims=True)
    tie = (V == top).sum(1) > 1
    crowd = np.where(tie, np.nan, V.argmax(1) == df.intended.to_numpy())
    # One rater against the majority of the others.
    agree = np.full(len(V), np.nan)
    for i, v in enumerate(V):
        hit = tot = 0.0
        for c in np.flatnonzero(v):
            rest = v.copy()
            rest[c] -= 1
            m = np.flatnonzero(rest == rest.max())
            if len(m) == 1:
                tot += v[c]
                hit += v[c] * (m[0] == c)
        if tot:
            agree[i] = hit / tot
    return pd.DataFrame({"one_rater_intended": single, "crowd_intended": crowd, "one_rater_majority": agree})


def calibration(probs, df, bins=10):
    """Top-label probability against the share of raters who chose that label."""
    V = df[VOTES].to_numpy(float)
    share = V / V.sum(1, keepdims=True)
    top = probs.argmax(1)
    conf, got = probs.max(1), share[np.arange(len(V)), top]
    edges = np.linspace(0, 1, bins + 1)
    k = np.clip(np.digitize(conf, edges) - 1, 0, bins - 1)
    rows = [{"predicted": float(conf[k == b].mean()), "raters": float(got[k == b].mean()), "n": int((k == b).sum())}
            for b in range(bins) if (k == b).sum() >= 20]
    ece = sum(r["n"] * abs(r["predicted"] - r["raters"]) for r in rows) / sum(r["n"] for r in rows)
    return {"ece": float(ece), "bins": rows}


def flips_per_second(probs, mask, fps=15):
    lab = probs.argmax(-1)
    pair = mask[:, 1:] & mask[:, :-1]
    return float(((lab[:, 1:] != lab[:, :-1]) & pair).sum() / pair.sum() * fps)


def main():
    oof = ROOT / "data" / "oof"
    first = np.load(oof / "tcn_s0.npz")
    keep = ~first["is_ref"]  # the 91 neutral reference clips are never scored
    clips, mask = first["clips"][keep], first["mask"][keep]
    df = load_labels(clips).set_index("clip").loc[clips].reset_index()
    actor_ids, actors = np.unique(df.actor, return_inverse=True)
    rng = np.random.default_rng(RNG_SEED)
    boot = rng.multinomial(len(actor_ids), np.full(len(actor_ids), 1 / len(actor_ids)), N_BOOT)

    def mean_over_time(p, m=mask):
        return (p * m[..., None]).sum(1) / m.sum(1)[:, None]

    # ---- frame-level probabilities per method: list over seeds ----
    frame_probs = {}
    logits = load_features("enet_b0_8_va_mtl", logits=True)
    pre = np.zeros((len(clips), mask.shape[1], 6), np.float32)
    for i, c in enumerate(clips):
        p = softmax(logits[c][: mask.shape[1], PRETRAINED_IDX])
        pre[i, : len(p)] = p
    frame_probs["pretrained"] = [pre]
    for p in sorted(oof.glob("*.npz")):
        name = p.stem.rsplit("_s", 1)[0]
        z = np.load(p)
        assert (z["clips"][keep] == clips).all()
        frame_probs.setdefault(name, []).append(z["average"][keep].astype(np.float32))
        if name != "tcn_noref":
            frame_probs.setdefault(name + "+cal", []).append(z["personal"][keep].astype(np.float32))

    res = {"n_clips": len(df), "n_actors": len(actor_ids), "classes": CLASSES, "methods": {}}
    clip_probs, scores = {}, {}
    for name, runs in frame_probs.items():
        cps = [mean_over_time(r) for r in runs]
        clip_probs[name] = cps
        scores[name] = sum(per_clip(c, df)[METRICS] for c in cps) / len(cps)
        res["methods"][name] = {
            **summarise(scores[name], actors, boot),
            "seeds": len(runs),
            "uar_intended": float(np.mean([scores[name].acc_intended[df.intended == k].mean() for k in range(6)])),
            "calibration": calibration(cps[0], df),
            "flips_per_s": float(np.mean([flips_per_second(r, mask) for r in runs])),
        }
        # What a viewer sees at the last moment of the clip, no averaging over the clip.
        last = mask.sum(1) - 1
        res["methods"][name]["acc_last_reading"] = float(np.mean(
            [(r[np.arange(len(r)), last].argmax(1) == df.intended).mean() for r in runs]))

    smooth = [trailing_mean(r, mask) for r in frame_probs["frame+cal"]]
    last = mask.sum(1) - 1
    res["methods"]["frame+cal"]["smoothed_2s"] = {
        "flips_per_s": float(np.mean([flips_per_second(r, mask) for r in smooth])),
        "acc_last_reading": float(np.mean([(r[np.arange(len(r)), last].argmax(1) == df.intended).mean() for r in smooth])),
    }

    # ---- paired differences: tcn minus the others, same clips, same actor resamples ----
    hum = human_reference(df)
    res["human"] = summarise(hum, actors, boot)
    pairs = [("tcn+cal", "tcn"), ("tcn+cal", "frame+cal"), ("tcn+cal", "tcn_noblend+cal"), ("tcn+cal", "tcn_blendonly+cal"),
             ("tcn+cal", "tcn_hard+cal"), ("tcn+cal", "tcn_mbf+cal"), ("tcn", "tcn_noref"), ("tcn", "pretrained")]
    res["paired"] = [{"a": a, "b": b, **summarise(scores[a] - scores[b], actors, boot)} for a, b in pairs if b in scores]
    one = pd.DataFrame({"acc_intended": hum.one_rater_intended, "acc_majority": hum.one_rater_majority})
    for a in ("tcn", "tcn+cal"):
        res["paired"].append({"a": a, "b": "one human rater", **summarise(scores[a][one.columns] - one, actors, boot)})

    # ---- confusion, unsure threshold, groups ----
    P = clip_probs["tcn+cal"][0]
    cm = np.zeros((6, 6), int)
    np.add.at(cm, (df.intended.to_numpy(), P.argmax(1)), 1)
    V = df[VOTES].to_numpy(float)
    res["confusion_tcn"] = cm.tolist()
    res["confusion_human"] = [V[df.intended == k].sum(0).astype(int).tolist() for k in range(6)]
    conf, ok = P.max(1), P.argmax(1) == df.intended
    res["selective"] = [{"threshold": t, "coverage": float((conf >= t).mean()), "accuracy": float(ok[conf >= t].mean()),
                         "accuracy_below": float(ok[conf < t].mean())} for t in (0.35, 0.4, 0.45, 0.5, 0.6)]
    demo = pd.read_csv(ROOT / "data" / "CREMA-D" / "VideoDemographics.csv").set_index("ActorID")
    g = df.join(demo, on="actor")
    g["AgeGroup"] = pd.cut(g.Age, [0, 29, 44, 200], labels=["20-29", "30-44", "45+"]).astype(str)
    s = scores["tcn+cal"].assign(rater=hum.one_rater_intended)
    res["groups"] = []
    for col in ("Sex", "Race", "AgeGroup"):
        for val, idx in g.groupby(col).indices.items():
            if g.iloc[idx].actor.nunique() < 5:
                continue  # too few people to say anything
            r = summarise(s.iloc[idx][["acc_intended", "tv_votes", "rater"]].reset_index(drop=True), actors[idx], boot)
            res["groups"].append({"by": col, "group": val, "actors": int(g.iloc[idx].actor.nunique()), "clips": len(idx), **r})

    # ---- same subset as the VLM ----
    vlm = ROOT / "data" / "vlm.csv"
    if vlm.exists():
        v = pd.read_csv(vlm).set_index("clip")
        pos = np.array([i for i, c in enumerate(df["clip"]) if c in v.index])
        sub = df.iloc[pos].reset_index(drop=True)
        Pv = v.loc[sub["clip"], [f"p_{c}" for c in CLASSES]].to_numpy()
        sv = per_clip(Pv, sub)
        sb = {"n_clips": len(sub), "methods": {"qwen3_vl_4b": summarise(sv, actors[pos], boot)}}
        for n in ("pretrained", "tcn", "tcn+cal"):
            sb["methods"][n] = summarise(scores[n].iloc[pos].reset_index(drop=True), actors[pos], boot)
        sb["tcn_minus_qwen"] = summarise(scores["tcn"].iloc[pos].reset_index(drop=True) - sv, actors[pos], boot)
        sb["human"] = summarise(hum.iloc[pos].reset_index(drop=True), actors[pos], boot)
        sb["qwen_ms_median"] = float(v.ms.median())
        sb["qwen_peak_gb"] = float(v.peak_gb.max())
        sb["qwen_label_mass_median"] = float(v.label_mass.median())
        sb["qwen_predicted_counts"] = dict(zip(CLASSES, np.bincount(Pv.argmax(1), minlength=6).tolist()))
        res["vlm_subset"] = sb

    for extra in ("shipped", "robustness", "browser", "vlm_latency"):
        p = ROOT / "reports" / f"{extra}.json"
        if p.exists():
            res[extra] = json.loads(p.read_text())
    out = ROOT / "reports" / "results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=1, allow_nan=False))
    shutil.copy(out, ROOT / "web" / "results.json")

    pct = lambda d: f"{100*d['mean']:.1f} [{100*d['lo']:.1f}, {100*d['hi']:.1f}]"
    print(f"{'method':18s} {'acc intended':22s} {'acc majority':22s} {'TV to votes':22s}  ECE  flips/s  last")
    for n, m in res["methods"].items():
        print(f"{n:18s} {pct(m['acc_intended']):22s} {pct(m['acc_majority']):22s} {pct(m['tv_votes']):22s} "
              f"{100*m['calibration']['ece']:4.1f}  {m['flips_per_s']:5.2f}  {100*m['acc_last_reading']:.1f}")
    print("frame smoothed 2s:", res["methods"]["frame+cal"]["smoothed_2s"])
    print("human:", {k: pct(v) for k, v in res["human"].items()})
    for r in res["paired"]:
        print(f"  {r['a']} minus {r['b']}: intended {pct(r['acc_intended'])}  majority {pct(r['acc_majority'])}")
    print("selective:", [(r["threshold"], round(r["coverage"], 2), round(r["accuracy"], 2)) for r in res["selective"]])
    if "vlm_subset" in res:
        b = res["vlm_subset"]
        print(f"subset of {b['n_clips']}:", {k: pct(v["acc_intended"]) for k, v in b["methods"].items()},
              "tcn-qwen", pct(b["tcn_minus_qwen"]["acc_intended"]), "qwen", b["qwen_ms_median"], "ms", b["qwen_predicted_counts"])


if __name__ == "__main__":
    main()
