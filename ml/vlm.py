"""Zero-shot Qwen3-VL-4B on a fixed, class-balanced subset of CREMA-D (video only).

The subset (80 clips per class, 480 in total, spread over all actors) is drawn
once with a fixed seed. Every method is also scored on it, so the comparison is
clip for clip. The model sees 8 evenly spaced full frames, no audio, and the class
probabilities are read from the next-token logits of the six label words, so no
answer can fail to parse. Resumable. Output: data/vlm.csv
"""
import argparse
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("USE_HUB_KERNELS", "0")  # plain PyTorch ops, no downloaded binaries

import cv2
import numpy as np
import pandas as pd

CLASSES = ["Anger", "Disgust", "Fear", "Happy", "Neutral", "Sad"]
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
PROMPT = (
    "These are frames from a short video of one person, in time order. "
    "Which expression does the person's face show? "
    "Answer with exactly one word from this list: Anger, Disgust, Fear, Happy, Neutral, Sad."
)


def subset(per_class=80, seed=0):
    df = pd.read_csv(ROOT / "data" / "labels.csv")
    parts = [g.sample(per_class, random_state=seed) for _, g in df.groupby("intended")]
    return pd.concat(parts).sort_values("clip")["clip"].tolist()


def frames(clip, n=8):
    from PIL import Image

    cap = cv2.VideoCapture(str(ROOT / "data" / "CREMA-D" / "VideoFlash" / f"{clip}.flv"))
    fr = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        fr.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    idx = np.linspace(0, len(fr) - 1, n).round().astype(int)
    return [Image.fromarray(fr[i]) for i in idx]


def main():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    out = ROOT / "data" / "vlm.csv"
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    todo = [c for c in subset() if not len(done) or c not in set(done["clip"])]
    if args.limit:
        todo = todo[: args.limit]

    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda").eval()
    ids = [proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in CLASSES]
    assert len(set(ids)) == len(ids), "label words must start with different tokens"

    rows = done.to_dict("records")
    for k, clip in enumerate(todo):
        images = frames(clip)
        msg = [{"role": "user", "content": [*({"type": "image", "image": i} for i in images), {"type": "text", "text": PROMPT}]}]
        t0 = time.perf_counter()
        inp = proc.apply_chat_template(
            msg, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to("cuda")
        with torch.inference_mode():
            logits = model(**inp, logits_to_keep=1).logits[0, -1].float()
        full = logits.softmax(-1)
        ms = (time.perf_counter() - t0) * 1000
        p = logits[ids].softmax(-1).cpu().numpy()
        rows.append({
            "clip": clip, **{f"p_{c}": float(v) for c, v in zip(CLASSES, p)},
            "label_mass": float(full[ids].sum()), "top_token": proc.tokenizer.decode(full.argmax()),
            "ms": ms, "peak_gb": torch.cuda.max_memory_allocated() / 2**30,
        })
        if (k + 1) % 40 == 0 or k + 1 == len(todo):
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"{k + 1}/{len(todo)} last {ms:.0f} ms", flush=True)


if __name__ == "__main__":
    main()
