# How the TruthLens model was developed

Team: Gradient Debuggers. Members: Srivatsa Shashikumar Rao (PES1PGX25CS072), V Bhargavaramakrishna (PES1PGX25CS076).

Sections follow the evaluation sheet, in order. Numbers come from the final run (see the
results table in `MODEL_PLAN.md`); nothing here is an estimate presented as a result.

## 1. Problem understanding
- Task: given a short video, output the probability that it is AI-generated, a verdict (likely real, uncertain, likely AI)
  and evidence a person can check. The app decides on its own trained model; it calls no outside AI service.
- Output contract: `predictions.csv` with header `filename,p_fake`, one row per test clip, probability in [0, 1].
- Honest framing: a score is an estimate, not proof. The data is small and comes from a few sources, so the main risk is
  a model that learns *where a video came from* instead of *whether it is AI*.

## 2. Data preparation and analysis
- Training data: 312 videos (156 real, 156 AI) in `data/original_videos` and `data/fake_reels`; 40 unlabelled test clips
  kept untouched in `testdata` until a final model exists.
- Audit result: 312 readable videos, 0 quarantined, 1 near-duplicate pair inside the AI class (merged into one group
  for validation), and the 6 provided sample videos are exact copies of training videos.
- **Sources are very unbalanced.** Real videos come from only 4 recordings (three podcasts and one stand-up set,
  38 to 40 clips each). AI videos come from about 13 accounts (from 1 to 30 clips each). Clips of the same source look
  alike, so a random split would leak and overstate accuracy.
- **Shortcut check.** A model given only file metadata (resolution, bitrate, codec and so on) reaches an AUC of about 0.71,
  so metadata alone partly separates the classes. For that reason metadata is never used as a model input and is kept
  only as the baseline every real model must clearly beat.
- **Grouped validation.** Videos are grouped by source (filename stem, with near-duplicates merged) and whole groups are
  held out together (`StratifiedGroupKFold`, 4 folds). In addition a fixed set of held-out sources
  (`real:standup_harshgujral`, `ai:alvaya`, `ai:thomas`; 80 videos) is never used for training or tuning.
- Limitation to state: the CNN's AI source label is the part of the filename before the first underscore, so several
  accounts starting with `ai_` fall into one group. This only makes validation stricter, not looser.

## 3. Algorithm and model selection, with justification
Three families are built on the same videos and compared on the same held-out sources; the final model is the fusion if,
and only if, it beats each part on its own.

### 3a. Branch A: hand-crafted forensic features + a trained classifier
- Why: small data (232 to 312 videos) favours compact, well-understood features and models; it is fast, needs no GPU
  and can be explained exactly with SHAP.
- Sampling: 16 spatially spread frames plus 4 windows of 5 consecutive frames per video.
- 32 features in five families: temporal (frame difference, optical-flow speed and variation, brightness flicker and
  jumps), frequency (FFT and DCT high-frequency share, mid-band energy, spectral slope), noise and texture,
  colour (clipping, drift, saturation) and compression (blockiness, empty DCT coefficients).
- Candidates, same grouped folds, default settings first and then a random search of at most 20 configurations:
  logistic regression, decision tree, random forest, gradient boosting and a small neural network
  (MLP, hidden layers 32-16, scaled inputs, L2 penalty). Ties within one standard deviation go to the more explainable model.
- Probabilities are calibrated (Platt scaling) on out-of-fold predictions, then clipped to [0.02, 0.98].

### 3b. Branch B: a convolutional network trained from scratch (`src/truthlens/cnn/`)
Why a CNN at all: hand-crafted features summarise a whole video in 32 numbers. A CNN looks at the pixels of individual
frames and can find texture patterns we did not think to measure. Why from scratch and small: with 232 training videos a
large pretrained network fine-tuned end to end overfits; a small network with strong regularisation is the safer start.
A pretrained, frozen backbone is tried next (plan step 3).

**Input and frame dimensions**
| Choice | Value | Reason |
|---|---|---|
| Frames per video | 16, evenly spaced over the clip | Covers the whole clip, not just the start; 16 frames x 232 videos = 3,712 training images |
| Stored frame size | 160 x 160 x 3 (RGB, uint8) | Keeps the cache small: 312 x 16 x 160 x 160 x 3 = about 383 MB |
| Training crop | random 128 x 128 | Position jitter acts as augmentation and makes the model ignore where things sit in the frame |
| Test crop | centre 128 x 128 | Deterministic scores |
| Other augmentation | horizontal flip (p = 0.5), brightness gain within +/-10% | Cheap, cannot create AI-like artefacts |
| Resizing note | frames are shrunk with area averaging | Fine pixel noise is partly lost; this is why Branch A, which measures full-resolution traces, is kept alongside |

**Layers and dimensionality** (width w = 24, input 3 x 128 x 128; each block is conv 3x3 -> BatchNorm -> ReLU, twice, then 2x2 max-pool)
| Block | Channels in -> out | Output size | Parameters |
|---|---|---|---|
| 1 | 3 -> 24 | 24 x 64 x 64 | 5,928 |
| 2 | 24 -> 48 | 48 x 32 x 32 | 31,296 |
| 3 | 48 -> 96 | 96 x 16 x 16 | 124,800 |
| 4 | 96 -> 192 | 192 x 8 x 8 | 498,432 |
| Head | global average pool -> 192, dropout 0.5, linear 192 -> 1 | 1 logit | 193 |
| **Total** | | | **660,649** (about 0.66 million) |

Design reasons:
- **3 x 3 kernels, two per block (VGG style):** two stacked 3 x 3 convolutions see a 5 x 5 area with fewer parameters than one 5 x 5 and add an extra non-linearity.
- **Channels double while resolution halves (24, 48, 96, 192):** early layers detect fine local texture where the image is large; later layers combine them into broader patterns while the map is small. The widths keep compute low.
- **Receptive field:** after block 4 each output cell sees about 76 x 76 pixels of the 128 x 128 crop, enough for local artefacts, and the global average pool then looks at the whole crop.
- **BatchNorm after each conv:** stabilises training on a small, noisy dataset and allows a higher learning rate.
- **Global average pooling instead of a large dense layer:** removes about a million parameters a flattened layer would add (192 x 8 x 8 inputs), the largest overfitting risk on this much data.
- **Dropout 0.5 before the final linear layer, weight decay 0.01:** regularisation.
- **Output = one logit (AI positive), trained with binary cross-entropy:** matches the required probability output.
- **Optimiser:** AdamW, one-cycle learning-rate schedule peaking at 0.002, batches of 64 frames, 12 epochs.
- **Video score:** the average of the 16 frame probabilities, so one odd frame cannot decide a video.
- **Hardware:** runs on the Mac GPU (MPS) when available, otherwise CPU.

### 3c. Branch C (planned): frozen pretrained backbone + our own trained head
EfficientNet-B0 (or MobileNetV3) gives a fixed-length embedding for each of the 16 frames (EfficientNet-B0: 1,280 numbers per frame). We then train (a) a logistic regression on the mean embedding and (b) a small GRU over the 16-frame sequence so temporal flicker is modelled. The pretrained weights are not changed; everything that makes the decision is trained here on the supplied data.

### 3d. Fusion
A logistic regression takes the out-of-fold scores of the branches as inputs and is calibrated again. A branch stays only if it raises the held-out AUC. The fusion weights also show how much each branch contributed to a given verdict.

## 4. Model performance and evaluation
- Metrics: ROC-AUC with a 95% bootstrap interval (resampled by group), PR-AUC, Brier score, log-loss, and the share of videos left "uncertain".
- Tests of honesty: nested grouped cross-validation, a permutation test (labels shuffled; the real AUC must sit far above that distribution), an ablation by feature family, a metadata-only baseline, and the fixed held-out sources.
- Results table (same held-out videos for every row; fill from `MODEL_PLAN.md`):
  | Model | Held-out 80 AUC | Rotation AUC (mean +/- std) |
  |---|---|---|
  | Metadata only | not run | about 0.71 (audit) |
  | A: hand-crafted + logistic regression | 0.956 | 0.862 ± 0.151 |
  | B: CNN from scratch | 0.781 | 0.803 ± 0.086 |
  | C: pretrained EfficientNet-B0 + ViT-B/16, logistic head (shipped, v0004) | 1.000 | 0.976 ± 0.022 |
  | Fusion of hand-crafted + CNN | 0.963 | 0.793 ± 0.171 (rejected) |
- Stress test (shipped-recipe model, 80 held-out videos): AUC stays at 0.958 or above after low bitrate, 360p, centre crop, greyscale and flip, so the model does not depend on colour or file format. Verdicts do move (4 to 19% flip), so the fixed 0.5 cut-off is the weak point.
- Head-and-shoulders crop (to reduce the effect of props and captions): alone it reaches rotation AUC 0.934, so the model's signal is not only the scene, but adding it to the shipped model does not help (concat 0.960 to 0.976 against 0.976, held-out accuracy 0.912 against 0.925). Not adopted.
- A rule that held back "likely AI" for dark or captioned clips was tested and rejected: it would have turned 79 of 135 correct AI verdicts into "uncertain" and fixed 1 of 6 wrong ones. Those clips now only get a warning.
- Results are also exported to Excel (Batch and Train pages, three sheets: Summary, Model comparison, Predictions).

## 5. Explainability
- Branch A: exact SHAP values per video, turned into plain sentences with a percentile against real and AI training videos, plus a five-layer report (verdict, evidence for, evidence against, reliability, model-level reason).
- Branch B/C: per-frame scores show which frames pushed the verdict; the Detect page shows the highlighted frames.
- Fusion: the branch weights show which branch carried the decision.
- Grad-CAM heatmaps (frame level, 8x8 map) show which regions influenced a frame's score. They do not show where a video was edited. Heat on the background or captions instead of the face means the scene, not an artefact, is driving the score, and the Detect page says so.
- Stated limits: SHAP and Grad-CAM explain the model's behaviour, not the physical cause of an artefact.

## 6. Working product and UI
- FastAPI service plus Streamlit UI, local or Docker compose. Pages: Detect (upload, verdict banner, evidence, frames, reliability), Approach and results, and for the admin key: Dataset audit, Train and validate, Batch test (`predictions.csv` and Excel), Models and settings, Presentation mode.
- Security: sidebar-typed key held in session only, admin and user roles decided by the API, upload checks (magic bytes, size, decode limits), no videos stored.

## 7. Presentation
Presentation mode walks the script in order: result, model comparison, features, failure cases, live demo. Use a synthetic or public clip on stage, never a private one.
