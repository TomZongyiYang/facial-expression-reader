"""Face cropping and preprocessing shared by training and evaluation.

web/js/face.js mirrors `crop_box` and the normalisation constants. If you change
one, change the other: tests/test_pipeline.py compares them.
"""
import cv2
import numpy as np

SAMPLE_FPS = 15
# Landmarks stop at the upper forehead, so the box grows more at the top.
MARGIN_X, MARGIN_TOP, MARGIN_BOTTOM = 0.08, 0.15, 0.05

BACKBONES = {
    # name: (input size, mean, std, feature dim)
    "enet_b0_8_va_mtl": (224, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), 1280),
    "mbf_va_mtl": (112, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), 512),
}


def crop_box(xs, ys, width, height):
    """Pixel box (x0, y0, x1, y1) around normalised landmarks, clipped to the frame."""
    x0, x1 = float(np.min(xs)) * width, float(np.max(xs)) * width
    y0, y1 = float(np.min(ys)) * height, float(np.max(ys)) * height
    w, h = x1 - x0, y1 - y0
    return (
        int(max(0, np.floor(x0 - MARGIN_X * w))),
        int(max(0, np.floor(y0 - MARGIN_TOP * h))),
        int(min(width, np.ceil(x1 + MARGIN_X * w))),
        int(min(height, np.ceil(y1 + MARGIN_BOTTOM * h))),
    )


def crop_face(rgb, box, size):
    x0, y0, x1, y1 = box
    return cv2.resize(rgb[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_LINEAR)


def normalise(crops_u8, backbone):
    """uint8 NHWC RGB -> float32 NCHW."""
    _, mean, std, _ = BACKBONES[backbone]
    x = crops_u8.astype(np.float32) / 255.0
    x = (x - np.array(mean, np.float32)) / np.array(std, np.float32)
    return x.transpose(0, 3, 1, 2)
