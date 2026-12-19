# TruthLens: Explain It Simply

**Team:** Gradient Debuggers
**Members:** Srivatsa Shashikumar Rao (PES1PGX25CS072) and V Bhargavaramakrishna (PES1PGX25CS076)
**Challenge:** Real or AI? Detecting synthetic videos

---

## 1. The 30-second pitch

- TruthLens takes a short video and says how likely it is to be AI-generated.
- It gives a **probability**, a **verdict** (likely real, uncertain, likely AI) and the **evidence** behind it.
- It says **"uncertain"** when it is not sure, instead of guessing.
- The decision comes from **our own trained model**. No outside AI service is called.

---

## 2. Problem Understanding (10 marks)

- AI videos now look real, so people cannot judge by eye.
- A wrong "AI" label on a real video harms the creator. A wrong "real" label lets fakes spread.
- So we do three things:
  1. Give a probability, not just yes or no.
  2. Allow an "uncertain" answer.
  3. Show why, so a person can check.
- Rules we followed: only the supplied 312 training videos, and videos stay private.

---

## 3. Data Preparation and Analysis (25 marks)

- **Training data:** 312 videos, 156 real and 156 AI. **Test data:** 40 unlabelled clips.
- **Balanced** classes, so accuracy is not inflated by one class.
- Videos come from different **sources** (accounts or channels). We found that the source matters a lot.
- **Frames:** 16 frames taken evenly across each clip, so the whole video is covered.
- **Frame size:** each frame is resized (160 px whole view, 224 px detail crops) and normalised.
- **Checks on the data:** frame rate, duration, resolution, codec and bitrate are read for every clip.
- **Format shortcuts found:** many AI reels have dark backgrounds or burned-in captions. We measured this on the 312 videos: 95 of 156 AI clips and 24 of 156 real clips are flagged. Because the model could learn this shortcut, we show a warning instead of trusting it blindly.
- **Fair split:** we never test on sources the model trained on (see section 6).

---

## 4. Algorithm / Model Selection and Justification (15 marks)

**What we use**

1. A pretrained **EfficientNet-B0** looks at each frame (whole view and detail crops).
2. A pretrained **ViT-B/16** looks at each frame as a second opinion.
3. The 16 frame results are **averaged** into one feature set per video.
4. A **logistic regression** turns those features into a score.
5. **Platt calibration** makes the score behave like a real probability.
6. Rule: below 0.35 is likely real, above 0.65 is likely AI, in between is uncertain.

**Why this and not something bigger**

- Only 312 videos. Big networks trained from scratch overfit.
- Pretrained models already know what images look like, so we keep them **frozen** and train only a small, simple top.
- A linear top is **explainable**: we can show exactly how much each part pushed the score.

**What we tried and rejected** (measured with the same fair test)

- Hand-crafted features with random forest, and a small CNN trained from scratch: much weaker.
- EfficientNet plus GRU over time: weaker.
- ConvNeXt, Swin, head-and-shoulders crop, 32 frames, format normalisation: no real gain.
- Our rule: keep a new model only if it beats the current one on both tests.

---

## 5. Model Performance and Evaluation (10 marks)

| Test | Result |
|---|---|
| Rotation (4 folds, each leaving out whole real sources) | AUC 0.976 on average |
| Held-out 80 videos from unseen sources | AUC 1.000, accuracy 92.5% |
| Out-of-fold on all 312 videos | accuracy 89.7% (280 correct) |
| Calibration (Brier score) | 0.087 |
| Share marked uncertain | 14.1% |

- **Stress tests:** the score stays strong after low bitrate, 360p, cropping, greyscale and flipping. Some verdicts (4 to 19%) do change, so we say so.
- **Where it fails:** errors cluster in a few sources (for example one stand-up and one podcast source). This is source shift, not random noise.
- **Test clips:** the 40 unlabelled clips were scored once. We do not know their accuracy and do not claim one.

---

## 6. Explainability (15 marks)

- **Score band:** we re-draw the frames and show how much the score moves. A wide band means less trust.
- **Per-frame timeline:** which of the 16 frames look AI-like.
- **Grad-CAM heatmap:** warm regions are where the model looked. Heat on the face supports the score. Heat on the background or captions weakens it.
- **Why this result tab:** plain reasons, plus how much each part of the model pushed the score toward AI or real. These numbers add up exactly, because the top model is linear.
- **Video and sampling tab:** duration, frame rate, resolution, how many frames sampled and how far apart.
- **Checks run tab:** frames decoded, model files verified by checksum, features valid, clip similar to training videos.
- **Honest warnings:** dark background and caption warning, and an "outside training" flag.

---

## 7. Working Product and UI (15 marks)

- **Detect page:** upload a video, get verdict card, probability, evidence and heatmap.
- **Results dashboard:** all experiments, charts, rotation heatmap, stress test, and a download of the test predictions (Excel and CSV).
- **Batch mode:** score many clips and export to Excel.
- **Architecture:** Streamlit UI, FastAPI service, a model registry with checksums, and roles (user and admin).
- **Output file:** `predictions.csv` with `filename,p_fake`, 40 rows, values between 0 and 1.

---

## 8. Presentation (10 marks): a 3-minute flow

1. **Problem** (20 s): fake videos look real; we need a probability and a reason.
2. **Data** (30 s): 312 videos, 16 frames each, source-aware splits.
3. **Model** (40 s): frozen EfficientNet plus ViT, logistic regression, calibration.
4. **Results** (40 s): AUC 0.976 on unseen sources, 14% uncertain, where it fails.
5. **Demo** (40 s): upload a clip, show verdict, heatmap, "why this result".
6. **Limits and next steps** (10 s): source shift, scene shortcuts, more varied data.

---

## 9. Likely questions and short answers

- **Why not train a big CNN?** Only 312 videos. It overfits. Frozen pretrained features generalise better.
- **Is the accuracy real?** Yes for the supplied data. We tested on sources the model had not seen.
- **Why is the test accuracy not reported?** The 40 clips have no labels. We scored them once and did not tune on them.
- **Why "uncertain"?** Honest answer when the score is between 0.35 and 0.65 or the frames disagree.
- **Can the model be fooled by dark videos or captions?** Partly. We found this shortcut and warn the user.
- **Do you use an AI API?** No. The verdict comes only from our trained model.
- **What would improve it?** More varied real and AI sources, and a face-region check.
