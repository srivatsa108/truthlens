# Model plan and handoff (19 Dec, event day)

Read this before touching modelling code. It is the agreed plan; follow it in order.

## Current state
- Data: `../data/original_videos` (156 real, 4 sources) and `../data/fake_reels` (156 AI, ~13 accounts).
  `../testdata` holds the 40 unlabelled event clips. **Do not touch testdata until a final model exists.**
- Audit done: 312 videos, 0 quarantined, 1 near-duplicate pair inside AI (merged into one group),
  6 sample videos are exact copies of training videos. Metadata-only AUC about 0.71 = shortcut risk.
- `config/truthlens.toml`: `grouping = "filename"` (groups = source), `n_splits = 4`,
  candidates `logistic, tree, rf, gb, mlp`. The batch-size cap was removed.
- Hand-crafted feature extraction: 247/312 cached in a VM run; rerun `extract` on the Mac to finish (cache makes it fast).
- CNN (VS Code session): `src/truthlens/cnn/*`, `scripts/cnn_extract.py` (frame cache done, 312),
  `scripts/cnn_train.py` (from-scratch FrameCNN, 16 frames, 160 px). No result recorded yet.
- Excel export exists: `GET /v1/results/xlsx`, buttons on Batch and Train pages.

## Rules (both agents)
1. Held-out test sources are fixed: `TEST_SOURCES` in `src/truthlens/cnn/training.py`
   (`real:standup_harshgujral`, `ai:alvaya`, `ai:thomas`, 80 videos). Never train or tune on them.
2. Every model is scored on the same 80 held-out videos, and also with leave-one-real-source-out
   rotation (4 folds; each fold holds out one real source plus a share of AI accounts). Report mean ± std.
3. Never use filenames, paths or file metadata as features.
4. A new branch is kept only if it beats the previous best on the same held-out evaluation.
5. Never print, describe or copy video or frame contents; aggregates only. Videos never go into the repo or ZIP.

## Steps
| # | Task | Done when |
|---|---|---|
| 1 | Finish `scripts/cnn_train.py` run; record test AUC and per-source means | AUC written in the results table below |
| 2 | Baseline A: finish `extract`, run `train` and `evaluate`; also score A on the 80 held-out videos and the 4-fold rotation | Table row filled |
| 3 | CNN v2: frozen pretrained EfficientNet-B0 (torchvision weights) gives a per-frame embedding; train (a) mean-pool + logistic, (b) small GRU/LSTM over the 16 embeddings. Keep the best of v1, v2a, v2b | Table rows filled |
| 4 | Fusion: logistic regression on out-of-fold scores of A and the best CNN; Platt calibration. Keep only if it beats both | Table row filled |
| 5 | Wire the winner into the app: DetectionService, batch job and Excel; SHAP for A, branch weights for the fusion | Detect page shows a verdict; tests pass |
| 6 | Run batch on `testdata` once: `predictions.csv` (header `filename,p_fake`) + Excel | CSV validates |
| 7 | Docs: update architecture doc and SYSTEM_DESIGN.md; write `docs/MODEL_DEVELOPMENT.md` mapped to the evaluation sheet (problem understanding, data prep, model selection, performance, explainability, product/UI, presentation) | `make docs-check` clean except names/SRNs |

Dropped for today: audio (likely shortcut: podcast speech vs reel music), pulse/blink (unreliable on short reels),
fine-tuning a full backbone (overfits on 232 training videos).

## Team decisions (from the chat; not written anywhere else)
- Team name: **Gradient Debuggers**. Members: Srivatsa Shashikumar Rao (PES1PGX25CS072) and V Bhargavaramakrishna (PES1PGX25CS076). Already in README.txt; add to every doc title block.
- The teacher allows **pretrained models** (e.g. EfficientNet, ViT), but the final model must be **trained by us**
  (frozen backbone + our own trained head/GRU/fusion is fine). CNNs, ANNs and LSTMs are all welcome.
- The teacher wants **more training data from Kaggle later**, only after the supplied-data model is complete.
  External data goes in `../external/real` and `../external/ai` (outside the repo), is used for training only,
  is always evaluated on the supplied held-out sources, and is kept only if it improves them. Record dataset names
  and licences in README.txt.
- Final results must also be delivered as **Excel** (already built: Batch and Train pages, `/v1/results/xlsx`).
  `predictions.csv` stays the official submission file.
- The app makes the decision itself: no external AI APIs, no RAG, no MCP in the product.
- Hosting: local for the demo; Docker compose exists if needed later.
- Evaluation sheet (marked on paper): Problem Understanding; Data Preparation & Analysis; Algorithm/Model Selection &
  Justification; Model Performance & Evaluation; Explainability; Working Product & UI; Presentation.
  `docs/MODEL_DEVELOPMENT.md` (step 7) must have one section per line, in that order.
- Differentiator that proves accuracy: the results table above (same held-out sources for every model, rotation
  mean ± std, permutation test, metadata-only shortcut baseline), shown on the Presentation page.

## Work split if two agents run at once
- Agent 1 (e.g. Antigravity or VS Code): steps 1 and 3 (CNN files only: `src/truthlens/cnn/`, `scripts/cnn_*`).
- Agent 2 (e.g. Claude Sonnet): steps 2, 4, 5, 6, 7 (everything else). Agent 2 waits for step 3's numbers before step 4.
- Never edit the same file at the same time; commit after each step with a clear message.

## Results table (final run)
Rotation AUC is mean ± std over the 4 leave-one-real-source-out folds. Held-out accuracy is at the 0.5 threshold.

| Model | Held-out 80 AUC | Held-out acc | Rotation AUC mean ± std | Notes |
|---|---|---|---|---|
| Metadata only (shortcut check) | not run | not run | 0.71 (audit) | audit number, not on this evaluation |
| A: hand-crafted, random forest | 0.458 | n/a | 0.864 ± 0.160 | Fails on the held-out stand-up source |
| A: hand-crafted, logistic regression | 0.956 | 0.513 | 0.862 ± 0.151 | Good ranking, scores shifted across sources (fold 4 AUC 0.64) |
| CNN v1 (from scratch) | 0.781 | 0.51 | 0.803 ± 0.086 | Overfits (train loss 0.007) |
| CNN v2a (EfficientNet-B0 mean pool) | 0.993 | 0.51 | 0.937 ± 0.041 | First pretrained model |
| CNN v2b (EfficientNet-B0 + GRU) | 0.711 | n/a | 0.749 ± 0.158 | Rejected |
| Fusion A + CNN (random forest) | 0.647 | n/a | 0.862 ± 0.196 | Rejected |
| Fusion A (logistic) + v0003 stack | 0.963 | 0.500 | 0.793 ± 0.171 | Rejected: the hand-crafted branch drags the CNN down |
| v0001: EfficientNet-B0, source-balanced | 0.993 | 0.738 | 0.958 ± 0.028 | |
| v0003: EfficientNet-B0 160 px + 2-crop 224 px | 1.000 | 0.875 | 0.970 ± 0.024 | Previous shipped model |
| Normalised 720p, 25 fps, 1.5 Mbps input | 0.984 | 0.738 | 0.943 ± 0.040 | Slightly worse; not adopted |
| 32 frames + flip averaging (160 px) | 0.984 | 0.713 | 0.949 ± 0.033 | No gain |
| ConvNeXt-Tiny alone | 0.971 | 0.913 | 0.973 ± 0.041 | Rejected: weakest fold 0.901 |
| Swin-T alone | 0.997 | 0.950 | 0.922 ± 0.061 | Rejected |
| ViT-B/16 alone | 0.993 | 0.950 | 0.969 ± 0.028 | Rejected alone |
| **v0004: EfficientNet-B0 multiscale + ViT-B/16 (shipped)** | **1.000** | **0.925** | **0.976 ± 0.022** | Passed rule 6 over v0003 (weakest fold 0.941 vs 0.940) |
| Head-and-shoulders crop alone (upper-centre of each frame) | 0.914 | 0.725 | 0.934 ± 0.048 | Rejected alone, but 0.93 AUC from the head region alone shows the signal is not only props or captions |
| v0004 + head crop (concat) | 0.998 | 0.912 | 0.960 ± 0.032 | Rejected: no gain over v0004 |
| v0004 + wider upper crop (concat) | 0.999 | 0.912 | 0.976 ± 0.026 | Rejected: ties on AUC, lower held-out accuracy and weakest fold |

Stress test of v0003 (80 held-out videos): AUC stays at 0.958 or above after low bitrate, 360p, 85% centre crop, greyscale and flip (greyscale 1.000), so it does not rely on colour or on file format. Scores do shift: 4 to 19% of verdicts flip under these changes, so the fixed 0.5 cut-off is the weak point, not the ranking.

Std is over the 4 rotation folds (one real source each), so it is a spread across sources, not a confidence interval.
Rotation folds that hold out the stand-up source are the hardest for every model.
Weights: frozen torchvision EfficientNet_B0 IMAGENET1K_V1 in `models/pretrained/` (git-ignored), SHA-256 in `SHA256SUMS`, checked before each load.

## How to run on the Mac
```
cd truthlens
make api            # terminal 1
make ui             # terminal 2, admin key from .env
.venv/bin/python scripts/cnn_train.py
```
UI order: Dataset -> Run data audit; Train and validate -> Extract, Train, Evaluate; Batch test (only after step 4).
