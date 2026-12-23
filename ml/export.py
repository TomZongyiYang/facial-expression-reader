"""Train the model that ships with the demo and write everything web/ needs.

Six "demo actors" are held out of training completely. Their clips are the
samples on the page and the test set for the shipped ONNX files, so what visitors
see is always an unseen person. The number of epochs is the median from
cross-validation; no held-out actor influences it.

    python ml/export.py --config tcn
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from onnx import TensorProto, helper

import face as F
from models import CausalHead
from train import CLASSES, CONFIGS, Data, clip_mean, fit, predict

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


DOWNLOADS = ["models/backbone.onnx", "models/head.onnx", "models/face_landmarker.task",
             "vendor/mediapipe/wasm/vision_wasm_internal.wasm",
             "vendor/ort/ort-wasm-simd-threaded.asyncify.wasm", "vendor/ort/ort-wasm-simd-threaded.wasm"]


def write_download_sizes():
    """The page needs real sizes for its progress figure."""
    p = WEB / "models" / "config.json"
    cfg = json.loads(p.read_text())
    cfg["downloads"] = {f: (WEB / f).stat().st_size for f in DOWNLOADS}
    p.write_text(json.dumps(cfg, indent=1))


def demo_actors(df, seed=7):
    """Three women and three men, drawn at random."""
    demo = pd.read_csv(ROOT / "data" / "CREMA-D" / "VideoDemographics.csv")
    demo = demo[demo.ActorID.isin(df.actor)]
    return sorted(int(a) for _, g in demo.groupby("Sex") for a in g.ActorID.sample(3, random_state=seed))


def export_backbone(name, path):
    """Expose the feature vector that feeds the last layer; drop the unused classifier."""
    m = onnx.load(ROOT / "models" / f"{name}.onnx")
    g = m.graph
    last = g.node[-1]
    assert last.op_type == "Gemm"
    dim = F.BACKBONES[name][3]
    feat = last.input[0]
    unused = set(last.input[1:])
    g.node.remove(last)
    g.node.append(helper.make_node("Identity", [feat], ["features"]))
    del g.output[:]
    g.output.append(helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch_size", dim]))
    keep = [i for i in g.initializer if i.name not in unused]
    del g.initializer[:]
    g.initializer.extend(keep)
    s = F.BACKBONES[name][0]
    d = g.input[0].type.tensor_type.shape.dim[0]
    d.dim_value = 1
    g.output[0].type.tensor_type.shape.dim[0].dim_value = 1
    onnx.checker.check_model(m)
    # Folding the fixed input size away leaves plain convolutions for WebGPU.
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so.optimized_model_filepath = str(path)
    ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    return s


def transcode(clip, dst):
    import imageio_ffmpeg

    src = ROOT / "data" / "CREMA-D" / "VideoFlash" / f"{clip}.flv"
    subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(src), "-an",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-g", "1", "-movflags", "+faststart", str(dst)],
        check=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="tcn")
    args = ap.parse_args()
    backbone, blend, kernel, target, use_ref = CONFIGS[args.config]
    data = Data(backbone, blend)
    held = demo_actors(data.df)
    is_held = torch.tensor(data.df.actor.isin(held).to_numpy(), device="cuda")
    train, test = (~is_held).nonzero()[:, 0], is_held.nonzero()[:, 0]
    eps = np.concatenate([np.load(p)["best_epochs"] for p in (ROOT / "data" / "oof").glob(f"{args.config}_s*.npz")])
    n_epochs = int(np.median(eps))
    model, average, _ = fit(data, train, None, kernel, target, seed=0, use_ref=use_ref, fixed_epochs=n_epochs)
    scored = test[~data.is_ref[test]]
    shipped = {"actors": held, "n_clips": len(scored), "epochs": n_epochs}
    for mode, ref in (("average", average), ("personal", data.personal(scored))):
        p = clip_mean(predict(model, data, scored, ref), data.mask[scored])
        shipped[f"acc_{mode}_neutral"] = (p.argmax(1) == data.intended[scored]).float().mean().item()
    print("held-out demo actors:", shipped)
    (ROOT / "reports" / "shipped.json").write_text(json.dumps(shipped, indent=1))

    (WEB / "models").mkdir(exist_ok=True)
    rf = model.receptive_field
    head_path = WEB / "models" / "head.onnx"
    m = model.cpu().eval()
    x = torch.randn(1, rf, data.feat_dim + data.blend_dim)
    r = average.cpu()[None]
    torch.onnx.export(m, (x, r), str(head_path), input_names=["input", "ref"], output_names=["logits"],
                      opset_version=18, dynamo=True, external_data=False, verbose=False)
    want = m(x, r).detach().numpy()
    got = ort.InferenceSession(str(head_path), providers=["CPUExecutionProvider"]).run(
        None, {"input": x.numpy(), "ref": r.numpy()})[0]
    assert np.abs(want - got).max() < 1e-4, np.abs(want - got).max()
    r.numpy().astype("<f4").tofile(WEB / "models" / "neutral.bin")
    size = export_backbone(backbone, WEB / "models" / "backbone.onnx")
    shutil.copy(ROOT / "models" / "face_landmarker.task", WEB / "models")

    names = json.loads((ROOT / "ml" / "blendshapes.json").read_text())
    _, mean, std, dim = F.BACKBONES[backbone]
    (WEB / "models" / "config.json").write_text(json.dumps({
        "classes": CLASSES, "backbone": backbone, "backbone_file": "backbone.onnx", "head_file": "head.onnx",
        "input_size": size, "mean": mean, "std": std, "feat_dim": dim, "blend_dim": 52, "window": rf,
        "sample_fps": F.SAMPLE_FPS, "unsure_below": 0.45, "blendshapes": names, "held_out_actors": held,
        "epochs": n_epochs,
    }, indent=1))

    refs = data.df[data.is_ref.cpu().numpy() & data.df.actor.isin(held)]
    (ROOT / "data" / "held_out_refs.json").write_text(json.dumps({str(a): c for a, c in zip(refs.actor, refs["clip"])}))

    write_download_sizes()

    # Samples: one clip per expression, each from a different held-out actor. Picked at
    # random, not by whether the model gets them right.
    samples = WEB / "samples"
    samples.mkdir(exist_ok=True)
    rng = np.random.default_rng(3)
    order, listing = rng.permutation(held), []
    for k, c in enumerate(CLASSES):
        rows = data.df[(data.df.actor == order[k]) & (data.df.intended == k) & ~data.is_ref.cpu().numpy()]
        clip = rows["clip"].iloc[rng.integers(len(rows))]
        transcode(clip, samples / f"{clip}.mp4")
        i = int(np.flatnonzero(data.df.actor.to_numpy() == order[k])[0])
        data.personal(torch.tensor([i], device="cuda"))[0].cpu().numpy().astype("<f4").tofile(samples / f"neutral_{order[k]}.bin")
        listing.append({"file": f"{clip}.mp4", "neutral": f"neutral_{order[k]}.bin", "label": f"Actor {k + 1}, asked to show {c.lower()}", "clip": clip})
    (samples / "samples.json").write_text(json.dumps(listing, indent=1))
    for p in sorted((WEB / "models").iterdir()):
        print(f"{p.stat().st_size / 1e6:7.2f} MB  {p.name}")


if __name__ == "__main__":
    main()
