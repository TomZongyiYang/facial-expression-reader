"""Actor-independent 5-fold cross-validation of the temporal head and its ablations.

For test fold k, fold k+1 is used for early stopping and the other three for
training, so no choice is ever made on test actors. Out-of-fold per-frame
probabilities for every clip are saved to data/oof/<config>_s<seed>.npz and
scored by ml/evaluate.py.

    python ml/train.py --configs tcn frame --seeds 0 1
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as TF

import face as F
from models import CausalHead, pad_left

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Anger", "Disgust", "Fear", "Happy", "Neutral", "Sad"]
VOTES = [f"votes_{c}" for c in CLASSES]
MIN_FRAMES, MAX_FRAMES = 8, 90  # drops 2 broken clips; truncates 1 that runs for a minute

CONFIGS = {
    # name: (backbone or None, use blendshapes, kernel, target, personal neutral reference)
    "tcn": ("enet_b0_8_va_mtl", True, 3, "votes", True),
    "frame": ("enet_b0_8_va_mtl", True, 1, "votes", True),
    "tcn_noref": ("enet_b0_8_va_mtl", True, 3, "votes", False),
    "tcn_noblend": ("enet_b0_8_va_mtl", False, 3, "votes", True),
    "tcn_blendonly": (None, True, 3, "votes", True),
    "tcn_hard": ("enet_b0_8_va_mtl", True, 3, "intended", True),
    "tcn_mbf": ("mbf_va_mtl", True, 3, "votes", True),
}
P_PERSONAL = 0.7  # share of training samples that get the person's own neutral reference
NEUTRAL = CLASSES.index("Neutral")


def load_features(backbone=None, folder="features", logits=False):
    """dict clip -> (T, D) array; D = CNN features (or logits) then blendshapes."""
    out = {}
    for p in sorted((ROOT / "data" / folder).glob("*.npz")):
        z = np.load(p)
        parts = []
        if backbone:
            parts.append(z[f"{backbone}_{'logits' if logits else 'feat'}"].astype(np.float32))
        if not logits:
            parts.append(z["blend"].astype(np.float32))
        X = np.concatenate(parts, 1)
        ends = np.cumsum(z["lengths"])
        for clip, e, n in zip(z["clips"], ends, z["lengths"]):
            out[str(clip)] = X[e - n : e]
    return out


def load_labels(clips):
    df = pd.read_csv(ROOT / "data" / "labels.csv")
    df = df[df["clip"].isin(clips)].reset_index(drop=True)
    return df


class Data:
    """All clips as one padded GPU tensor."""

    def __init__(self, backbone, blend, device="cuda"):
        feats = load_features(backbone)
        feats = {k: v[:MAX_FRAMES] for k, v in feats.items() if len(v) >= MIN_FRAMES}
        self.df = load_labels(feats)
        self.feat_dim = F.BACKBONES[backbone][3] if backbone else 0
        self.blend_dim = 52 if blend else 0
        D = self.feat_dim + self.blend_dim
        self.T = max(len(v) for v in feats.values())
        n = len(self.df)
        self.X = torch.zeros(n, self.T, D, dtype=torch.float16, device=device)
        self.mask = torch.zeros(n, self.T, dtype=torch.bool, device=device)
        for i, c in enumerate(self.df["clip"]):
            v = feats[c][:, :D] if blend or not backbone else feats[c][:, : self.feat_dim]
            self.X[i, : len(v)] = torch.from_numpy(v).to(device)
            self.mask[i, : len(v)] = True
        V = torch.tensor(self.df[VOTES].fillna(0).to_numpy(), dtype=torch.float32, device=device)
        self.has_votes = V.sum(1) > 0
        self.votes = V / V.sum(1, keepdim=True).clamp(min=1)
        self.intended = torch.tensor(self.df.intended.to_numpy(), device=device)
        self.fold = torch.tensor(self.df.fold.to_numpy(), device=device)
        self._neutral_references()

    def _neutral_references(self, seed=0):
        """Mean features of every clip where the actor was asked to be neutral.

        One such clip per actor, drawn at random, is that actor's reference at test
        time. Those clips are flagged in `is_ref` and never scored.
        """
        n = len(self.df)
        idx = torch.arange(n, device=self.X.device)
        self.clip_means = torch.cat([
            (self.X[b].float() * self.mask[b][..., None]).sum(1) / self.mask[b].sum(1)[:, None]
            for b in idx.split(256)])
        rng = np.random.default_rng(seed)
        self.is_ref = torch.zeros(n, dtype=torch.bool, device=self.X.device)
        self.ref_clip = torch.zeros(n, dtype=torch.long, device=self.X.device)
        actors = self.df.actor.to_numpy()
        neutral = self.df.intended.to_numpy() == NEUTRAL
        rows = [None] * n
        for a in np.unique(actors):
            own = np.flatnonzero((actors == a) & neutral)
            pick = int(rng.choice(own))
            self.is_ref[pick] = True
            self.ref_clip[torch.from_numpy(np.flatnonzero(actors == a)).to(self.X.device)] = pick
            for i in np.flatnonzero(actors == a):
                rows[i] = own[own != i]
        width = max(len(r) for r in rows)
        table = np.zeros((n, width), int)
        for i, r in enumerate(rows):
            table[i] = np.resize(r, width)
        self.own_neutral = torch.from_numpy(table).to(self.X.device)

    def average_neutral(self, train):
        return self.clip_means[train[self.intended[train] == NEUTRAL]].mean(0)

    def personal(self, idx):
        return self.clip_means[self.ref_clip[idx]]


def predict(model, data, idx, ref, batch=512):
    """`ref`: (D,) to use one reference for everybody, or (len(idx), D) for personal ones."""
    model.eval()
    ref = ref.expand(len(idx), -1) if ref.ndim == 1 else ref
    out = []
    with torch.inference_mode():
        for b, r in zip(idx.split(batch), ref.split(batch)):
            out.append(model(pad_left(data.X[b].float(), model.receptive_field - 1), r).softmax(-1))
    return torch.cat(out)


def clip_mean(p, mask):
    m = mask[..., None].float()
    return (p * m).sum(1) / m.sum(1)


def fit(data, train, val, kernel, target, seed, use_ref=True, epochs=30, patience=6, lr=3e-4, dropout=0.5,
        wd=0.05, fixed_epochs=None):
    """Returns model, average neutral reference, best epoch. lr and dropout were chosen on validation folds."""
    torch.manual_seed(seed)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    model = CausalHead(data.feat_dim, data.blend_dim, kernel=kernel, dropout=dropout).cuda()
    average = data.average_neutral(train)
    base = (lambda b: data.personal(b)) if use_ref else (lambda b: average.expand(len(b), -1))
    some = train[torch.randperm(len(train), generator=gen, device="cuda")[:2000]]
    frames = (data.X[some].float() - base(some)[:, None])[data.mask[some]]
    model.mean.copy_(frames.mean(0))
    model.std.copy_(frames.std(0).clamp(min=1e-3))
    del frames
    y = data.votes if target == "votes" else TF.one_hot(data.intended, 6).float()
    total = fixed_epochs or epochs
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = total * (len(train) // 64 + 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    # Expressions build up from a neutral start, so later frames count for more.
    ramp = torch.linspace(0.2, 1.0, data.T, device="cuda")
    best, best_state, best_epoch = 1e9, None, 0
    for ep in range(total):
        model.train()
        for b in train[torch.randperm(len(train), generator=gen, device="cuda")].split(64):
            if use_ref:
                pick = torch.randint(data.own_neutral.shape[1], (len(b), 1), generator=gen, device="cuda")
                own = data.clip_means[data.own_neutral[b].gather(1, pick)[:, 0]]
                use = torch.rand(len(b), 1, generator=gen, device="cuda") < P_PERSONAL
                ref = torch.where(use, own, average)
            else:
                ref = average.expand(len(b), -1)
            x = pad_left(data.X[b].float(), model.receptive_field - 1)
            logp = model(x, ref).log_softmax(-1)
            w = data.mask[b] * ramp
            loss = (-(y[b][:, None] * logp).sum(-1) * w).sum() / w.sum()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if fixed_epochs:
            continue
        v = val[~data.is_ref[val]]
        p = clip_mean(predict(model, data, v, base(v)), data.mask[v]).clamp(min=1e-6)
        vloss = -(y[v] * p.log()).sum(1).mean().item()
        if vloss < best:
            best, best_epoch = vloss, ep + 1
            best_state = {k: t.clone() for k, t in model.state_dict().items()}
        elif ep + 1 - best_epoch >= patience:
            break
    if best_state:
        model.load_state_dict(best_state)
    return model.eval(), average, best_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    args = ap.parse_args()
    out = ROOT / "data" / "oof"
    out.mkdir(exist_ok=True)

    cache = {}
    for name in args.configs:
        backbone, blend, kernel, target, use_ref = CONFIGS[name]
        if (backbone, blend) not in cache:
            cache.clear()
            torch.cuda.empty_cache()
            cache[(backbone, blend)] = Data(backbone, blend)
        data = cache[(backbone, blend)]
        for seed in args.seeds:
            t0 = time.time()
            average = torch.zeros(len(data.df), data.T, 6, device="cuda")
            personal = torch.zeros_like(average)
            eps = []
            for k in range(5):
                test = (data.fold == k).nonzero()[:, 0]
                val = (data.fold == (k + 1) % 5).nonzero()[:, 0]
                train = ((data.fold != k) & (data.fold != (k + 1) % 5)).nonzero()[:, 0]
                model, avg_ref, ep = fit(data, train, val, kernel, target, seed, use_ref)
                average[test] = predict(model, data, test, avg_ref)
                personal[test] = predict(model, data, test, data.personal(test)) if use_ref else average[test]
                eps.append(ep)
            keep = ~data.is_ref
            acc = [(clip_mean(p, data.mask).argmax(1) == data.intended)[keep].float().mean().item()
                   for p in (average, personal)]
            np.savez_compressed(
                out / f"{name}_s{seed}.npz",
                clips=data.df["clip"].to_numpy().astype(str),
                average=average.half().cpu().numpy(),
                personal=personal.half().cpu().numpy(),
                mask=data.mask.cpu().numpy(),
                is_ref=data.is_ref.cpu().numpy(),
                best_epochs=np.array(eps),
            )
            print(f"{name} seed {seed}: accuracy vs intended {acc[0]:.4f} with average, {acc[1]:.4f} with personal neutral, "
                  f"best epochs {eps}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
