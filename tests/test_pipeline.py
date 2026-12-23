"""Fast checks for the mistakes that would silently invalidate the results.

    python -m pytest tests/test_pipeline.py
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))
import evaluate as V
import face as F
from models import CausalHead, pad_left

CFG = ROOT / "web" / "models" / "config.json"


def test_no_actor_is_in_two_folds():
    df = pd.read_csv(ROOT / "data" / "labels.csv")
    assert df.groupby("actor").fold.nunique().max() == 1
    assert len(df) == 7442 and df.actor.nunique() == 91


def test_votes_are_face_only():
    raw = pd.read_csv(ROOT / "data" / "CREMA-D" / "finishedResponses.csv", low_memory=False)
    df = pd.read_csv(ROOT / "data" / "labels.csv").set_index("clip")
    clip = "1001_IEO_ANG_HI"
    n = ((raw.clipName == clip) & (raw.queryType == 2)).sum()
    assert df.n_votes[clip] == n


def test_head_never_sees_the_future():
    m = CausalHead(20, 5).eval()
    x, ref = torch.randn(1, 40, 25), torch.randn(1, 25)
    y = m(pad_left(x, m.receptive_field - 1), ref)
    x2 = x.clone()
    x2[:, 25:] += 10
    y2 = m(pad_left(x2, m.receptive_field - 1), ref)
    assert y.shape == (1, 40, 6)
    assert torch.equal(y[:, :25], y2[:, :25])
    assert not torch.allclose(y[:, 25:], y2[:, 25:])


def test_single_frame_baseline_uses_one_frame():
    m = CausalHead(20, 5, kernel=1).eval()
    assert m.receptive_field == 1
    x, ref = torch.randn(1, 10, 25), torch.randn(1, 25)
    assert torch.allclose(m(x, ref)[:, 7], m(x[:, 7:8], ref)[:, 0], atol=1e-6)


def test_neutral_reference_clips_are_excluded_from_scoring():
    z = np.load(ROOT / "data" / "oof" / "tcn_s0.npz")
    df = pd.read_csv(ROOT / "data" / "labels.csv").set_index("clip").loc[z["clips"][z["is_ref"]]]
    assert len(df) == 91 and df.actor.nunique() == 91 and (df.intended == 4).all()


def test_browser_and_python_crop_the_same_box():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.1, 1.1, (50, 20, 2))
    js = (
        "import {cropBox} from './web/js/face.js';"
        "import {readFileSync} from 'node:fs';"
        "const P=JSON.parse(readFileSync(0,'utf8'));"
        "console.log(JSON.stringify(P.map(p=>cropBox(p.map(([x,y])=>({x,y})),640,480))))"
    )
    out = subprocess.run(["node", "--input-type=module", "-e", js], cwd=ROOT, input=json.dumps(pts.tolist()), capture_output=True, text=True, check=True)
    expected = [list(F.crop_box(p[:, 0], p[:, 1], 640, 480)) for p in pts]
    assert json.loads(out.stdout) == expected


def test_metrics_on_a_hand_worked_example():
    df = pd.DataFrame([[0, 8, 2, 0, 0, 0, 0], [3, 0, 0, 0, 5, 5, 0]], columns=["intended", *V.VOTES])
    p = np.array([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0]], float)
    s = V.per_clip(p, df)
    assert s.acc_intended.tolist() == [1, 0]
    assert s.acc_majority[0] == 1 and np.isnan(s.acc_majority[1])  # raters tie
    assert s.tv_votes.tolist() == pytest.approx([0.2, 0.5])
    h = V.human_reference(df)
    assert h.one_rater_intended.tolist() == pytest.approx([0.8, 0.5])


@pytest.mark.skipif(not CFG.exists(), reason="run ml/export.py first")
def test_shipped_config_matches_training_code():
    c = json.loads(CFG.read_text())
    size, mean, std, dim = F.BACKBONES[c["backbone"]]
    assert (c["input_size"], tuple(c["mean"]), tuple(c["std"]), c["feat_dim"]) == (size, mean, std, dim)
    assert c["sample_fps"] == F.SAMPLE_FPS and c["window"] == CausalHead(4).receptive_field
    assert all((ROOT / "web" / f).stat().st_size == n for f, n in c["downloads"].items())
    clips = json.loads((ROOT / "web" / "samples" / "samples.json").read_text())
    assert all(int(s["clip"][:4]) in c["held_out_actors"] for s in clips)
