"""Build one label row per CREMA-D clip from the raw face-only crowd ratings.

Only `queryType == 2` (face only, no audio) responses are used, because the demo
only sees a face. Output: data/labels.csv
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CREMA = ROOT / "data" / "CREMA-D"
CLASSES = ["Anger", "Disgust", "Fear", "Happy", "Neutral", "Sad"]
LETTERS = ["A", "D", "F", "H", "N", "S"]
FILE_CODES = {"ANG": 0, "DIS": 1, "FEA": 2, "HAP": 3, "NEU": 4, "SAD": 5}
N_FOLDS = 5


def actor_folds(actors, demographics, seed=0):
    """Assign whole actors to folds, balancing sex across folds."""
    rng = np.random.default_rng(seed)
    folds = {}
    offset = 0
    for _, group in demographics.groupby("Sex"):
        ids = rng.permutation([a for a in group.ActorID if a in actors])
        for i, a in enumerate(ids):
            folds[int(a)] = (i + offset) % N_FOLDS
        offset += len(ids)
    return folds


def build():
    r = pd.read_csv(CREMA / "finishedResponses.csv", low_memory=False)
    r = r[(r.queryType == 2) & r.respEmo.isin(LETTERS)]
    votes = (
        r.groupby(["clipName", "respEmo"]).size().unstack(fill_value=0)
        .reindex(columns=LETTERS, fill_value=0)
    )
    votes.columns = [f"votes_{c}" for c in CLASSES]

    clips = sorted(p.stem for p in (CREMA / "VideoFlash").glob("*.flv"))
    df = pd.DataFrame({"clip": clips})
    df["actor"] = df["clip"].str[:4].astype(int)
    df["intended"] = df["clip"].str.split("_").str[2].map(FILE_CODES)
    df = df.merge(votes, left_on="clip", right_index=True, how="left")
    vote_cols = list(votes.columns)
    df["n_votes"] = df[vote_cols].sum(axis=1)

    demo = pd.read_csv(CREMA / "VideoDemographics.csv")
    df["fold"] = df.actor.map(actor_folds(set(df.actor), demo))
    return df


if __name__ == "__main__":
    df = build()
    assert df.intended.notna().all() and df.fold.notna().all()
    out = ROOT / "data" / "labels.csv"
    df.to_csv(out, index=False)
    V = df[[f"votes_{c}" for c in CLASSES]].to_numpy()
    print(f"{len(df)} clips, {df.actor.nunique()} actors -> {out.name}")
    print("clips without face-only votes:", int((df.n_votes.fillna(0) == 0).sum()))
    print("votes per clip:", df.n_votes.describe()[["min", "50%", "max"]].to_dict())
    rows = np.arange(len(df))
    ok = df.n_votes > 0
    print("individual rater accuracy vs intended:",
          round(V[rows, df.intended][ok].sum() / V[ok].sum(), 4))
    print(df.groupby("fold").agg(clips=("clip", "size"), actors=("actor", "nunique")))
    print("intended:", dict(zip(CLASSES, df.intended.value_counts().sort_index())))
