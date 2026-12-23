// Face cropping. Mirrors ml/face.py: change both together (tests/test_pipeline.py checks).
export const SAMPLE_FPS = 15;
export const MARGIN_X = 0.08;
export const MARGIN_TOP = 0.15;
export const MARGIN_BOTTOM = 0.05;
export const N_BLEND = 52;

/** Pixel box [x0, y0, x1, y1] around normalised landmarks, clipped to the frame. */
export function cropBox(points, width, height) {
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (const p of points) {
    if (p.x < x0) x0 = p.x;
    if (p.x > x1) x1 = p.x;
    if (p.y < y0) y0 = p.y;
    if (p.y > y1) y1 = p.y;
  }
  x0 *= width; x1 *= width; y0 *= height; y1 *= height;
  const w = x1 - x0, h = y1 - y0;
  return [
    Math.max(0, Math.floor(x0 - MARGIN_X * w)),
    Math.max(0, Math.floor(y0 - MARGIN_TOP * h)),
    Math.min(width, Math.ceil(x1 + MARGIN_X * w)),
    Math.min(height, Math.ceil(y1 + MARGIN_BOTTOM * h)),
  ];
}

/** Blendshape scores in the model's own index order, whatever order the task returns. */
export function blendVector(categories) {
  const v = new Float32Array(N_BLEND);
  for (const c of categories) if (c.index < N_BLEND) v[c.index] = c.score;
  return v;
}

/** Facial movements shown in the UI: average of the listed blendshapes. */
export const MOVEMENTS = [
  ["Brows lowered", ["browDownLeft", "browDownRight"]],
  ["Inner brows raised", ["browInnerUp"]],
  ["Outer brows raised", ["browOuterUpLeft", "browOuterUpRight"]],
  ["Eyes widened", ["eyeWideLeft", "eyeWideRight"]],
  ["Eyes narrowed", ["eyeSquintLeft", "eyeSquintRight"]],
  ["Blink", ["eyeBlinkLeft", "eyeBlinkRight"]],
  ["Smile", ["mouthSmileLeft", "mouthSmileRight"]],
  ["Mouth corners down", ["mouthFrownLeft", "mouthFrownRight"]],
  ["Upper lip raised", ["mouthUpperUpLeft", "mouthUpperUpRight"]],
  ["Lips pressed", ["mouthPressLeft", "mouthPressRight"]],
  ["Jaw open", ["jawOpen"]],
];
