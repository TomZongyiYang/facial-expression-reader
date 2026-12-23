"""Run the same per-frame pipeline the browser runs, over every CREMA-D clip.

video -> MediaPipe Face Landmarker (VIDEO mode, 15 fps) -> face crop -> CNN features

CPU worker processes decode and track faces; the main process runs the CNNs on
the GPU. Output: data/features/<shard>.npz, resumable.

    python ml/extract.py --workers 6
    python ml/extract.py --limit 24      # smoke test, separate output folder
"""
import argparse
import os
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "3")

import cv2
import numpy as np

import face as F

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = ROOT / "data" / "CREMA-D" / "VideoFlash"
TASK = ROOT / "models" / "face_landmarker.task"
N_BLEND = 52
SHARD = 500


def make_landmarker():
    import mediapipe as mp

    v = mp.tasks.vision
    return v.FaceLandmarker.create_from_options(
        v.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=TASK.read_bytes()),
            running_mode=v.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
        )
    )


def process_clip(clip, transform=None, path=None):
    """Returns clip name, 224 crops, 112 crops, blendshapes, number of frames sampled."""
    import mediapipe as mp

    cap = cv2.VideoCapture(str(path or VIDEOS / f"{clip}.flv"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 29.97
    if not 5 < fps < 121:
        fps = 29.97
    big, small, blend = [], [], []
    sampled, idx, next_t = 0, 0, 0.0
    # A new landmarker per clip, so tracking never leaks from one clip to the next.
    with make_landmarker() as lm:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            t = idx / fps
            idx += 1
            if t + 1e-6 < next_t:
                continue
            next_t += 1.0 / F.SAMPLE_FPS
            sampled += 1
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if transform:
                rgb = np.ascontiguousarray(transform(rgb))
            res = lm.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t * 1000)
            )
            if not res.face_landmarks:
                continue
            pts = res.face_landmarks[0]
            box = F.crop_box([p.x for p in pts], [p.y for p in pts], rgb.shape[1], rgb.shape[0])
            if box[2] - box[0] < 16 or box[3] - box[1] < 16:
                continue
            big.append(F.crop_face(rgb, box, 224))
            small.append(F.crop_face(rgb, box, 112))
            blend.append([c.score for c in res.face_blendshapes[0]][:N_BLEND])
    cap.release()
    pack = lambda x, s: np.stack(x) if x else np.zeros((0, s, s, 3), np.uint8)
    return clip, pack(big, 224), pack(small, 112), np.array(blend, np.float32).reshape(-1, N_BLEND), sampled


def load_backbone(name):
    """ONNX -> torch, so the GPU runs exactly the weights the browser gets."""
    import onnx
    import torch
    from onnx2torch import convert

    model = onnx.shape_inference.infer_shapes(onnx.load(ROOT / "models" / f"{name}.onnx"))
    # onnx2torch needs the rank of every BatchNorm input; inference loses it after
    # a dynamic Reshape in MobileFaceNet, where the tensor is always (batch, features).
    g = model.graph
    ranked = {v.name for v in g.value_info if len(v.type.tensor_type.shape.dim)}
    ranked |= {v.name for v in g.input}
    sizes = {i.name: i.dims[0] for i in g.initializer if len(i.dims)}
    for node in g.node:
        if node.op_type == "BatchNormalization" and node.input[0] not in ranked:
            for v in [v for v in g.value_info if v.name == node.input[0]]:
                g.value_info.remove(v)
            g.value_info.append(onnx.helper.make_tensor_value_info(
                node.input[0], onnx.TensorProto.FLOAT, ["n", sizes[node.input[1]]]))
    return convert(model).eval().cuda().to(memory_format=torch.channels_last)


def main():
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    clips = sorted(p.stem for p in VIDEOS.glob("*.flv") if p.stat().st_size > 2000)
    out_dir = ROOT / "data" / "features"
    if args.limit:
        clips = clips[:: max(1, len(clips) // args.limit)][: args.limit]
        out_dir = ROOT / "data" / "features_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    done = set()
    for p in out_dir.glob("*.npz"):
        done.update(np.load(p)["clips"].tolist())
    todo = [c for c in clips if c not in done]
    print(f"{len(clips)} clips, {len(done)} done, {len(todo)} to do", flush=True)

    nets = {}
    for name in F.BACKBONES:
        net = load_backbone(name)
        # Features are the input of the final Gemm layer; hook it to get both outputs.
        last = [m for m in net.modules() if isinstance(m, torch.nn.Linear)][-1]
        store = {}
        last.register_forward_pre_hook(lambda m, a, s=store: s.__setitem__("x", a[0]))
        nets[name] = (net, store)

    BATCH = 48  # fixed: every new batch size costs ~3 s of GPU setup

    @torch.inference_mode()
    def run(name, crops):
        _, mean, std, dim = F.BACKBONES[name]
        net, store = nets[name]
        mean, std = (torch.tensor(v, device="cuda").view(1, 3, 1, 1) for v in (mean, std))
        feats, logits = [np.zeros((0, dim), np.float16)], [np.zeros((0, 10), np.float32)]
        for i in range(0, len(crops), BATCH):
            part = crops[i : i + BATCH]
            full = np.zeros((BATCH, *crops.shape[1:]), np.uint8)
            full[: len(part)] = part
            x = torch.from_numpy(full).cuda().permute(0, 3, 1, 2).float().div_(255)
            y = net((x - mean) / std)[: len(part)]
            feats.append(store["x"][: len(part)].float().cpu().numpy().astype(np.float16))
            logits.append(y.float().cpu().numpy())
        return np.concatenate(feats), np.concatenate(logits)

    buf, t0, n_done = [], time.time(), 0
    keys = list(F.BACKBONES)

    def flush():
        if not buf:
            return
        shard = len(list(out_dir.glob("*.npz")))
        arrays = {
            "clips": np.array([b[0] for b in buf]),
            "lengths": np.array([len(b[1]) for b in buf]),
            "sampled": np.array([b[2] for b in buf]),
            "blend": np.concatenate([b[1] for b in buf]),
        }
        for k in keys:
            arrays[f"{k}_feat"] = np.concatenate([b[3][k][0] for b in buf])
            arrays[f"{k}_logits"] = np.concatenate([b[3][k][1] for b in buf])
        np.savez(out_dir / f"{shard:03d}.npz", **arrays)
        buf.clear()

    with Pool(args.workers, maxtasksperchild=200) as pool:
        for clip, big, small, blend, sampled in pool.imap_unordered(process_clip, todo, chunksize=4):
            buf.append((clip, blend, sampled, {keys[0]: run(keys[0], big), keys[1]: run(keys[1], small)}))
            n_done += 1
            if len(buf) >= SHARD:
                flush()
            if n_done % 250 == 0:
                rate = n_done / (time.time() - t0)
                print(f"{n_done}/{len(todo)}  {rate:.1f} clips/s  eta {(len(todo)-n_done)/rate/60:.1f} min", flush=True)
    flush()
    print(f"finished in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
