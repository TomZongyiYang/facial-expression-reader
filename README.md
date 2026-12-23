# Facial expression reader

Reads facial expressions from a webcam in real time, entirely in the browser.

**[Try the demo](https://tomzongyiyang.github.io/facial-expression-reader/)** (the first start downloads about 30 MB)

![The demo reading a sample clip: a face with tracking marks, the share of people who would pick each label, and facial movement bars](docs/demo.webp)

- **Private.** Video stays on the device. There is no server, and the page can only contact its own host.
- **Fast.** 15 readings a second on a laptop GPU, 10 on one CPU thread.
- **Shows doubt.** It predicts how a group of people would split between six labels, not just one answer.
- **Adapts to you.** With a short neutral clip of each new person, accuracy rises from 58.5% to 63.3%. One human rater, who
  did not see the neutral clip, gets 56.6%.

To run it locally: `python serve.py`, then open http://localhost:8765. No packages are needed for that. `web/` is a static
site, and every push to `main` that changes it is deployed to GitHub Pages.

## What I learned

1. **Knowing the person's neutral face helped more than modelling time.** Calibration added 4.8 points. Two seconds of
   temporal context added 0.9, which is within the noise.
2. **The training target decides what the model is good at.** Trained on people's votes, it agrees with people. Trained on
   what the actors were told to show, it is 9.6 points better at that and 8.3 points worse at matching people.
3. **A small trained model beat a general one at this task.** Qwen3-VL-4B without training reached 42.2% on a shared subset,
   against 59.4% here without calibration.
4. **End-to-end tests in a real browser paid off.** They showed that a library was sending usage reports to a third party,
   which the page now blocks.

## How it works

```
camera -> MediaPipe face mesh -> face crop -> EmotiEffLib CNN (frozen) -+
                              -> 52 facial movements -------------------+-> minus neutral face -> causal temporal head -> 6 label shares
```

Tracking runs on every frame and the model 15 times a second in a Web Worker, on WebGPU or, without it, on one CPU
thread. The trained part has about 0.2 million parameters and sees the last 2 seconds.

## Results

CREMA-D, 7,349 clips, 91 actors, 5-fold cross-validation with no actor shared between training and test. Brackets are 95%
intervals from resampling actors. "Votes" are the roughly 10 people per clip who saw the face without sound.

| | Matches intended emotion | Matches raters' majority | Share of votes misplaced |
|---|---|---|---|
| Pretrained CNN, averaged over the clip | 53.1% [50.8, 55.4] | 64.2% [62.1, 66.5] | 36.9% |
| **This model, not calibrated** | **58.5%** [56.0, 61.1] | **68.1%** [66.0, 70.3] | **34.3%** |
| **This model, calibrated** | **63.3%** [60.5, 65.9] | **74.1%** [72.1, 76.2] | **30.8%** |
| One human rater | 56.6% [54.9, 58.4] | 62.4% [61.1, 63.7] | |

On the same 474 clips, zero-shot Qwen3-VL-4B (8 frames, one prompt) matches the intended emotion in 42.2% [37.6, 47.5];
this model gets 59.4% uncalibrated and 63.6% calibrated. This compares a trained model with an untrained one. It does not
show what a fine-tuned or larger vision-language model could do.

What made a difference (calibrated model, percentage points of accuracy on the intended emotion):

| Change | Effect |
|---|---|
| Neutral-face calibration | +4.8 [3.1, 6.5] |
| CNN features added to facial movements alone | +12.1 [9.8, 14.3] |
| Facial movements added to CNN features | +0.5 [-0.2, 1.2], not clear |
| 2 seconds of context instead of single frames | +0.9 [-0.0, 1.8], not clear |
| Training on votes instead of the intended label | -9.6 [-11.7, -7.7], but +8.3 [6.4, 10.1] on the raters' majority |

- **Temporal modelling adds little.** Averaging a single-frame model over 2 seconds gives similar accuracy at the end of a
  clip (63.5% against 64.0%) and flickers less (0.4 against 0.8 label changes a second). The temporal head was kept because
  its shares are closer to the real votes (30.8% against 32.4% misplaced).
- **The shares are calibrated.** The top label's share differs from the raters' actual share by 1.2 points on average.
- **Votes or intent is a choice.** Trained on what actors were told to show, the same network reaches 72.9%, but it agrees
  less with what people see. The demo predicts what people see.

### Where it fails

- Sadness is recognised in 21% of clips (raters: 32%) and usually read as neutral. Fear: 42% (raters: 43%).
- Accuracy per actor ranges from 24% to 93%. It is 67.3% for women and 59.7% for men; raters show the same gap, 59.5% and 54.0%.
- Six actors were kept out of the shipped model for the samples. They happen to be hard to read: 54.7% for the model,
  45.8% for a human rater.

### Worse video

150 clips of those six actors, calibrated under the same conditions (interval about +/-7 points):

| Original | Dim, noisy | 120x90 | Out of focus | Side light | Head tilted 20 deg | Twice as far |
|---|---|---|---|---|---|---|
| 60.0% | 61.3% | 57.3% | **46.7%** | 59.3% | 59.3% | 60.0% |

### Speed (RTX 3080 Laptop, i7-11800H, Edge)

| | Video | Readings | Face tracking | Model, median / 95th percentile |
|---|---|---|---|---|
| WebGPU | 30 fps | 15.0 per second | 11 ms | 15 / 17 ms |
| CPU, one thread | 30 fps | 9.9 per second | 17 ms | 67 / 70 ms |
| Qwen3-VL-4B, in Python | | | | 604 / 606 ms, 8.7 GB of GPU memory |

The browser and Python pipelines choose the same label on 35 of 36 clips.

## Limits

- **Accuracy on real webcams has not been measured.** CREMA-D is acted, front-facing and filmed against a plain background.
- Calibrated results use a neutral clip that the raters and Qwen3-VL did not get. Compare those with the uncalibrated row.
- Learning rate, dropout and the calibration idea were chosen on validation actors, who are test actors in other folds.
  That can make the results slightly optimistic.
- Six labels only, without surprise or contempt. The facial movements are estimates, not FACS action unit scores.
- It reads expressions, not feelings. Do not use it to judge people.

## Reproduce

```
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python ml/labels.py        # labels and folds from the raw ratings
python ml/extract.py       # per-frame features, about 15 minutes
python ml/train.py         # cross-validation and ablations, about 12 minutes
python ml/vlm.py           # Qwen3-VL-4B baseline, about 7 minutes
python ml/export.py        # final model and samples into web/
python ml/robustness.py    # degraded video, about 5 minutes
python -m pytest tests/test_pipeline.py
python tests/browser_test.py   # needs serve.py running and Edge installed
python ml/evaluate.py      # reports/results.json, which also fills the page
```

`data/CREMA-D` is a Git LFS clone of the dataset (only `VideoFlash/` is needed). `models/` holds the EmotiEffLib ONNX files
and MediaPipe's `face_landmarker.task`.

## Credits and licences

CREMA-D (Open Database License), MediaPipe (Apache-2.0), EmotiEffLib (Apache-2.0; its weights were trained on research
datasets such as AffectNet), ONNX Runtime (MIT). Research demo, not for commercial use. The sample clips show CREMA-D actors.
MediaPipe's usage reporting to Google is blocked by the page's security policy.
