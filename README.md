# Deepfake Forensics: handcrafted cues vs a CNN on FaceForensics++ and Celeb-DF

A small, honest study of whether classical forensic features (sensor-noise residual statistics, edge density,
FFT spectrum) or a fine-tuned EfficientNet-B0 can detect face manipulations. Models are evaluated per
manipulation type, under extra compression, and cross-dataset.

**Headline: at this small scale nearly everything is close to chance. Only the handcrafted features on the
Deepfakes method show a consistent signal.** Read the Limitations section before drawing conclusions.

## Pipeline
1. `build_manifest.py`: samples frames from videos, detects and crops faces (OpenCV Haar), and writes one CSV
   manifest that every later stage reads. Splits follow the official FF++ train/val/test identity splits, never
   by frame. A leakage check confirmed that no identity appears in more than one split.
2. `forensics/features.py`: SPN residual (image minus wavelet-denoised image), Canny edge map, FFT power
   spectrum and radial profile, and a block-wise SPN anomaly map.
3. `train_classical.py`: 65 features per face (SPN statistics, edge density and radial FFT bins over 5 regions)
   fed to an SVM and a random forest. Hyperparameters were chosen on validation only.
4. `train_cnn.py`: ImageNet-pretrained EfficientNet-B0, light augmentation (flip, brightness), `pos_weight` for the
   roughly 1:4 real:fake imbalance, checkpoint chosen by validation AUC.
5. `evaluate.py`: frame-level and video-level AUC per manipulation type, compression level and dataset.
6. `make_c40.py`: re-encodes the FF++ test videos with ffmpeg at CRF 40 for the compression test.
7. `forensics/explain.py`: Grad-CAM and a Grad-CAM vs SPN-anomaly-map agreement score.
8. `app.py`: local Gradio demo.

## Setup
- FF++ C23 videos (Kaggle copy), 25 videos per method per split, 8 frames per video.
- Training set: about 125 videos (25 real + 100 fake, about 1,000 crops). Test set: about 104 videos
  (25 real + 25 per manipulation type).
- Celeb-DF v2 is used for testing only (50 videos: 25 real + 25 fake).
- "c40" here means the c23 test videos **re-encoded with ffmpeg at CRF 40**. It is an approximation, not the
  official c40 produced from raw video.
- All models were trained on FF++ c23 only.

## Results (AUC, frame-level / video-level)

| Model | FF++ c23 (all) | FF++ c40* (all) | Celeb-DF |
|---|---|---|---|
| SVM (handcrafted) | 0.583 / 0.643 | 0.648 / 0.660 | 0.570 / 0.589 |
| Random forest (handcrafted) | 0.572 / 0.590 | 0.612 / 0.633 | 0.513 / 0.506 |
| EfficientNet-B0 | 0.530 / 0.542 | 0.490 / 0.487 | 0.602 / 0.643 |

\*Re-encoded c40. The test composition changed (see Limitations), so this column is not directly comparable
to c23.

**Per manipulation type, FF++ c23**

| Model | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|
| SVM | 0.708 / 0.795 | 0.562 / 0.605 | 0.555 / 0.590 | 0.511 / 0.578 |
| Random forest | 0.687 / 0.717 | 0.590 / 0.602 | 0.524 / 0.506 | 0.490 / 0.503 |
| EfficientNet-B0 | 0.545 / 0.565 | 0.542 / 0.578 | 0.528 / 0.539 | 0.502 / 0.509 |

**Per manipulation type, re-encoded c40**

| Model | Deepfakes | Face2Face | FaceSwap | NeuralTextures |
|---|---|---|---|---|
| SVM | 0.695 / 0.722 | 0.645 / 0.637 | 0.608 / 0.626 | 0.621 / 0.631 |
| Random forest | 0.634 / 0.659 | 0.656 / 0.656 | 0.569 / 0.600 | 0.554 / 0.589 |
| EfficientNet-B0 | 0.438 / 0.426 | 0.511 / 0.520 | 0.522 / 0.527 | 0.508 / 0.494 |

Full output tables are in `results/`.

## Findings
- **Handcrafted features catch Deepfakes only.** The SVM reaches 0.71 frame / 0.80 video AUC on Deepfakes.
  Face2Face is borderline, while FaceSwap and NeuralTextures are at chance (NeuralTextures is the hardest). A
  plausible but untested explanation is that autoencoder-based Deepfakes leave smoother face regions that
  spectrum and edge statistics pick up.
- **Which features mattered (random-forest importances):** radial FFT bins and edge density led, with SPN
  kurtosis behind them. No SPN statistic led, which fits the expectation that c23 compression removes most
  sensor noise. Importances were spread evenly (the top feature carried only 0.033 of the total), so they are
  noisy with about 1,000 training crops.
- **The CNN overfit.** Training loss fell to about 0.015 while validation AUC stayed near 0.54. With about 125
  training videos (8 near-identical frames each), it memorized the training videos instead of learning
  transferable artifacts.
- **Cross-dataset:** the random forest falls to chance on Celeb-DF (0.513) and the SVM drops slightly (0.570).
  The CNN's Celeb-DF score (0.602) is higher than its FF++ score, but that gap is within noise and is not
  evidence of better generalization.
- **Compression:** the CNN is at chance on re-encoded c40. The classical c40 scores are higher than c23,
  which I do not read as robustness (see Limitations).
- **Grad-CAM vs SPN anomaly map:** mean Spearman agreement was -0.16 (real) and -0.11 (fake), i.e. close to zero. The two methods  highlight largely unrelated regions, consistent with the CNN not having learned the forensic cues the handcrafted features measure. Differences this small are within noise.

## Limitations
- **Small scale.** Each test row has about 25 videos per class. The standard error of video-level AUC is roughly
  +/-0.08, so most gaps between models and methods are not statistically meaningful. Training used about 125
  videos, far fewer than published FF++ training sets.
- **c40 is an approximation.** It is a second compression of c23 video, not the official c40.
- **The c40 test set is not comparable to c23.** The Haar detector missed more faces in heavily compressed
  frames (NeuralTextures kept 112 crops and FaceSwap 136, against 199 for real), so the surviving fakes are the
  easier, more frontal ones. Real and fake frames may also react differently to a second compression pass. The
  higher classical c40 scores are therefore inconclusive. A fairer comparison would use the same videos, with
  detections at both compression levels (not done).
- **Face detector.** OpenCV Haar was used because MediaPipe was unavailable in the training environment. It is
  less accurate than modern detectors and fails on low-resolution or non-frontal faces.
- **Single-frame detection.** No temporal cues are used.
- **Demo.** The Gradio demo is a research prototype with near-chance accuracy. It illustrates the forensic
  signals and is not a working detector.
- **Not done:** official c40, the Xception baseline, and a hosted demo.
- **Data.** FF++ and Celeb-DF restrict redistribution, so this repo contains no dataset frames or crops.

## Demo
`python app.py` launches a local Gradio app. Upload a face photo to see the fake score, face crop, Grad-CAM,
SPN anomaly map and FFT radial profile. It needs `efficientnet_b0_c23.pt` in the project root (not committed;
retrain with `train_cnn.py`).
In informal testing, the demo labeled a real webcam photo as "fake" with 100% confidence. This is a false positive, consistent with the near-chance AUC, overconfident outputs from an overfit model, and domain shift from FF++ video frames to a webcam photo. Do not rely on its scores.
![demo](assets/demo1.jpg)

## Reproducing
Local environment: Python 3.12 venv, `pip install -r requirements.txt`. Training and evaluation were run in a
Kaggle notebook with both datasets attached (its Python 3.13 environment has no MediaPipe, hence the Haar
detector). Pipeline order: `build_manifest.py`, `train_classical.py`, `train_cnn.py`, `make_c40.py`,
`evaluate.py`.