# Facial expression reader

A web app that reads facial expressions from a camera in real time. It runs entirely in the browser.

**[Open the demo](https://tomzongyiyang.github.io/facial-expression-reader/)** (the first start downloads about 30 MB)

![The demo reading a video clip: a face with tracking marks, the share of people who would pick each label, and facial movement bars](docs/demo.webp)

- **Private.** Video is processed on the device and never uploaded.
- **Real time.** About 15 readings a second on a laptop GPU and 10 on a single CPU thread.
- **Reports uncertainty.** It estimates how a group of people would divide between six labels instead of giving one answer.
- **Adapts to the user.** A short calibration on a neutral face makes readings more accurate.

## Usage

1. Open the demo, select **Start camera** and allow camera access.
2. Select **Calibrate to my neutral face** and keep a relaxed face for two seconds.
3. Read the result. The percentages estimate how many people would choose each label. If no label reaches 45%, the result
   is shown as "Unclear".

Without a camera, choose a sample clip or open a video file. The app uses WebGPU when the browser supports it and the CPU
otherwise. It has been tested in Microsoft Edge on Windows.

To run it locally, use `python serve.py` and open http://localhost:8765. This needs Python but no extra packages.

## Method

```
camera -> MediaPipe face mesh -> face crop -> EmotiEffLib CNN (frozen) -+
                              -> 52 facial movements -------------------+-> minus neutral face -> causal temporal head -> 6 label shares
```

MediaPipe tracks the face in every frame. Fifteen times a second, a pretrained EfficientNet-B0 from EmotiEffLib extracts
expression features from the face, and these are combined with MediaPipe's 52 facial movement scores. The neutral reference
is subtracted, and a small temporal network reads the last two seconds. Only this network, with about 0.2 million
parameters, was trained for this project.

The training data is CREMA-D: 7,442 clips of 91 actors, each labelled by about 10 people who saw the face without sound. The
network learns the distribution of their votes, not a single label.

This project is separate from the author's paper on [FPRL](https://tomzongyiyang.github.io/projects/fprl/). It shares the
idea of reading local facial movement over time but does not use the FPRL method.

## Evaluation

All results use 5-fold cross-validation on 7,349 clips, with no actor shared between training and test. The clips left out
are the 91 neutral references and two with too few usable frames. Brackets show 95% intervals from resampling actors.

| | Matches intended emotion | Matches raters' majority | Share of votes misplaced |
|---|---|---|---|
| Pretrained CNN, averaged over the clip | 53.1% [50.8, 55.4] | 64.2% [62.1, 66.5] | 36.9% |
| **This model, not calibrated** | **58.5%** [56.0, 61.1] | **68.1%** [66.0, 70.3] | **34.3%** |
| **This model, calibrated** | **63.3%** [60.5, 65.9] | **74.1%** [72.1, 76.2] | **30.8%** |
| One human rater | 56.6% [54.9, 58.4] | 62.4% [61.1, 63.7] | |

The predicted shares are well calibrated: the share given to the top label differs from the raters' actual share by 1.2
points on average.

### Ablation study

Change in accuracy on the intended emotion for the calibrated model, in percentage points:

| Component | Effect |
|---|---|
| Neutral-face calibration | +4.8 [3.1, 6.5] |
| CNN features added to facial movements alone | +12.1 [9.8, 14.3] |
| Facial movements added to CNN features | +0.5 [-0.2, 1.2] |
| Two seconds of context instead of single frames | +0.9 [-0.0, 1.8] |
| Training on votes instead of the intended label | -9.6 [-11.7, -7.7] |

### Comparison with a vision-language model

On the same 474 clips, zero-shot Qwen3-VL-4B (8 frames, one prompt) matches the intended emotion in 42.2% [37.6, 47.5]. This
model reaches 59.4% uncalibrated and 63.6% calibrated.

### Error analysis

- **By expression.** Sadness is recognised in 21% of clips (raters: 32%) and is usually read as neutral. Fear is recognised
  in 42% (raters: 43%).
- **By person.** Accuracy ranges from 24% to 93% across actors. It is 67.3% for women and 59.7% for men. Human raters show a
  similar but smaller gap, 59.5% and 54.0%.
- **Held-out actors.** Six actors were excluded from the released model and appear in the sample clips. They are harder to
  read than average: 54.7% for the model and 45.8% for a human rater.

### Robustness

Accuracy on 150 clips of the six held-out actors, calibrated under the same conditions. Intervals are about 7 points either
way.

| Original | Dim, noisy | 120x90 pixels | Out of focus | Side light | Head tilted 20 degrees | Twice as far |
|---|---|---|---|---|---|---|
| 60.0% | 61.3% | 57.3% | **46.7%** | 59.3% | 59.3% | 60.0% |

### Speed

Measured on an RTX 3080 Laptop GPU and an i7-11800H in Edge.

| | Video | Readings | Face tracking | Model, median / 95th percentile |
|---|---|---|---|---|
| WebGPU | 30 fps | 15.0 per second | 11 ms | 15 / 17 ms |
| CPU, one thread | 30 fps | 9.9 per second | 17 ms | 67 / 70 ms |
| Qwen3-VL-4B, in Python | | | | 604 / 606 ms, 8.7 GB of GPU memory |

The browser and Python pipelines choose the same label on 35 of 36 test clips.

## Discussion

**Calibration is the most useful component.** Faces differ at rest, and a model without a reference can mistake a person's
usual appearance for an expression. Subtracting a neutral reference added 4.8 points, more than either temporal context or
facial movement scores.

**Temporal context and facial movement scores add little.** The intervals for both include zero. Movement scores are
informative alone, at 51.2%, but largely repeat what the CNN features already contain. Averaging a single-frame model over
two seconds is nearly as accurate at the end of a clip (63.5% against 64.0%) and changes label less often (0.4 against 0.8
times a second). The temporal network was kept because its output is closer to the raters' votes (30.8% against 32.4%
misplaced).

**The training target defines what is measured.** Trained on the emotion the actors were asked to show, the same network
matches that intention in 72.9% of clips, but its agreement with the raters' majority falls from 74.1% to 65.9%. This app
is meant to describe how a face appears to other people, so it uses the raters' votes.

**The comparisons have limits.** The raters and Qwen3-VL did not see a neutral reference, so the uncalibrated result is the
fair comparison for both. Qwen3-VL was not trained on this data, and a fine-tuned or larger model could perform better.
Exceeding one rater shows closer agreement with the average viewer, not a better understanding of emotion.

## Limitations

- Accuracy on real webcam video has not been measured. CREMA-D is acted, front-facing and filmed against a plain background.
- Learning rate, dropout and the calibration method were chosen on validation actors who are test actors in other folds, so
  the results may be slightly optimistic.
- There are six labels: anger, disgust, fear, happy, neutral and sad. Surprise and contempt are not covered.
- Facial movement scores are estimates and are not equivalent to FACS action units.

## Responsible use

The app describes how a face looks to others. It does not detect what a person feels, and its accuracy varies between
people. It should not be used to assess individuals, for example in hiring, education, health care or law enforcement.

## Privacy

Video, images and results stay in the browser. The page's security policy allows connections only to its own host, which also
blocks the usage statistics that MediaPipe sends to Google by default. The page is hosted on GitHub Pages, and GitHub logs
visitors' IP addresses.

## Development

`web/` is a static site. Every push to `main` that changes it is deployed to GitHub Pages. To reproduce the training and
evaluation:

```
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python ml/labels.py            # labels and folds from the raw ratings
python ml/extract.py           # per-frame features, about 15 minutes
python ml/train.py             # cross-validation and ablations, about 12 minutes
python ml/vlm.py               # Qwen3-VL-4B baseline, about 7 minutes
python ml/export.py            # final model and samples into web/
python ml/robustness.py        # degraded video, about 5 minutes
python -m pytest tests/test_pipeline.py
python tests/browser_test.py   # needs serve.py running and Edge installed
python ml/evaluate.py          # reports/results.json, which also fills the page
```

`data/CREMA-D` is a Git LFS clone of the dataset, of which only `VideoFlash/` and the CSV files are needed. `models/` holds
the EmotiEffLib ONNX files and MediaPipe's `face_landmarker.task`.

## Licence

The code in this repository is available under the [MIT licence](LICENSE). The licence does not cover the third-party
software, model weights and video clips listed below, which keep their own terms.

## Credits

- [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D): Open Database License. The sample clips and the image above
  show CREMA-D actors.
- [MediaPipe](https://developers.google.com/edge/mediapipe): Apache-2.0
- [EmotiEffLib](https://github.com/sb-ai-lab/EmotiEffLib): Apache-2.0. Its weights were trained on research datasets such as
  AffectNet, whose terms may restrict commercial use.
- [ONNX Runtime](https://onnxruntime.ai): MIT
