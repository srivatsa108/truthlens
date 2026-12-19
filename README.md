# TruthLens: Real or AI? Detecting synthetic videos

TruthLens estimates `p_fake` (0 = real, 1 = AI-generated) for a short video, gives a verdict
(Real / Uncertain / AI generated) and explains the evidence. It is an estimate, not proof.
Everything runs offline on your machine; no video, frame or feature leaves it.

The submission readme is `README.txt`; the same tools, approach, results and limitations are below.

## Quick start

Requirements: Python 3.12, ffmpeg and ffprobe on the PATH (macOS: `brew install ffmpeg`), CPU only.

```bash
git clone https://github.com/srivatsa108/truthlens.git && cd truthlens
make install                                   # .venv + hash-pinned dependencies
python -c "import secrets; print(secrets.token_urlsafe(32))"   # run twice: user key, admin key
cp .env.example .env                           # set TRUTHLENS_USER_KEY and TRUTHLENS_ADMIN_KEY
```

Edit `.env` so the folder settings point at the supplied videos (kept outside this repo; quote
paths with spaces). Plain names (`DATA_ROOT`) and prefixed names (`TRUTHLENS_DATA_ROOT`) both work.

| Setting | Contents |
|---|---|
| `DATA_ROOT` | `original_videos/` (156 real) and `fake_reels/` (156 AI) |
| `SAMPLE_DIR` | `Real/`, `AI/`, `labels.csv` |
| `TEST_DIR` | the 40 unlabeled test videos (event day) |

## Run

Containers (UI on 127.0.0.1 only):

```bash
make build && make up        # open http://127.0.0.1:8501
make down
```

Or local processes, in two terminals:

```bash
set -a; source .env; set +a
make api                     # terminal 1, port 8000
make ui                      # terminal 2, open http://127.0.0.1:8501
```

If port 8000 is already used by something else, `make api` will fail to bind; stop that process first.
There is no command-line interface: every function is a page in the UI.

The API reads `.env` once, when it starts, from the folder it is started in (run it from the
repository root). After you edit `.env`, restart the API. A key set as an environment variable
overrides the one in `.env`, so do not pass keys on the command line.

## Using it

Type a key in the sidebar (it is kept in the browser session only). Paste it from `.env` without
quotes or spaces. After a correct key the sidebar says "Signed in as user" (or "admin") and shows
the active model. Switch between light and dark in the app menu (top right, then Settings).

- **USER key:** Detect, Approach, and viewing results.
- **ADMIN key:** also Dataset, Train and validate, Batch test, Models and settings.

Order of use:

1. **Dataset:** Run data audit (counts, quarantine of unreadable files, groups, shortcut check).
2. **Train and validate:** Extract features, Train model, Run intervals / permutation / ablation.
3. **Detect:** upload one video and read the Justification Report.
4. **Batch test:** choose the test folder, Run batch, download `predictions.csv`.

`predictions.csv` has the header `filename,p_fake`, one row per video with the file name exactly as
supplied, and `p_fake` clipped to [0.02, 0.98]. The download button appears only after the built-in
validator passes.

Optional: the robustness job (re-encode, resize, crop, blur, noise) is started with
`POST /v1/jobs/robustness` and the admin key.

## Tools used

Python 3.12, PyTorch and torchvision (frozen EfficientNet-B0 and ViT-B/16 ImageNet weights,
SHA-256 verified), OpenCV (headless), NumPy, SciPy, scikit-learn (StandardScaler, logistic
regression, Platt calibration), SHAP, Grad-CAM (custom PyTorch), FastAPI, Streamlit, Altair,
openpyxl, ffmpeg and ffprobe, Docker, ruff, mypy, pytest. Exact versions: requirements.txt.
AI coding assistants (Claude Code, Antigravity) were used to write, review and verify code and
documents; the team owns and can explain every design decision (see docs/TEACHBACK.md).
**Frameworks and what each is used for**

| Framework | Used for |
|---|---|
| PyTorch + torchvision | frozen EfficientNet-B0 and ViT-B/16 feature extraction, Grad-CAM |
| scikit-learn | StandardScaler, logistic regression, Platt calibration, grouped CV |
| FastAPI | the local API (jobs, roles, model registry) |
| Streamlit + Altair | the web UI and charts |
| OpenCV, ffmpeg/ffprobe | frame sampling and video checks |
| SHAP | feature-attribution checks |
| Docker | containers, no network, non-root |
| pytest, ruff, mypy | tests, lint, strict typing |

The pretrained backbones are used only as frozen feature extractors. The classifier head,
calibration, novelty check, thresholds and Grad-CAM layer are trained and built by us using ONLY
the supplied 312 training videos (no external video data).

## Approach

1. Data audit: 312 videos (156 real, 156 AI), 0 quarantined, no exact duplicate files and none
   shared across the two folders. Labels come from the folder names only. We could not verify
   them independently (see LIMITATIONS).
2. Shortcut check: a metadata-only model reaches about 0.71 AUC, so file metadata is excluded
   from the main model and kept only as a check.
3. Honest split (never random): fixed held-out sources (standup_harshgujral real; alvaya and
   thomas AI) = 80 videos (26%) never trained on; the other 232 (74%) train the model.
   A 4-fold leave-one-real-source-out rotation over all 312 videos checks that no source
   straddles train and test.
4. Model comparison on the same splits. Rotation AUC: hand-crafted features + random forest
   0.864; small CNN from scratch 0.803; EfficientNet + GRU 0.749; fusions 0.79 to 0.86; frozen
   encoders with format normalisation 0.943; 32 frames + flip 0.949; head crop alone 0.934.
   Rule: a new model replaces the shipped one only if it beats it on rotation AUC mean AND on
   held-out accuracy. A ConvNeXt variant (0.9785) failed that rule and was rejected.
5. Shipped model v0004: 16 evenly spaced frames; frozen EfficientNet-B0 (160 px global view and
   two 224 px crops, L2-normalised) plus frozen ViT-B/16, pooled over frames; source-balanced
   logistic regression; Platt calibration; p_fake clipped to [0.02, 0.98].
6. Verdict: p < 0.35 Real, p > 0.65 AI generated, otherwise Uncertain. A clip that looks unlike
   the training data (novelty below 0.44) is always called Uncertain.
7. Explainability: Grad-CAM overlays, per-frame AI probability timeline, uncertainty band,
   per-block contribution to the score, video and sampling details (frame rate, frames used,
   timestamps), six reliability checks, and a plain-language "why this result".

## Results

```text
Model v0004 (numbers from models/current manifest, trained on the 232 training videos):
  Rotation AUC (4 folds), mean +/- std     0.976 +/- 0.022  (folds 1.00, 0.984, 0.941, 0.977)
  Held-out 80 videos: AUC / accuracy       1.000 / 0.925   (Brier 0.073)
  Out-of-fold accuracy (312 videos)        0.897           (Brier 0.087)
  Pooled out-of-fold AUC                   0.949, 95% interval 0.838 to 0.999
  Share of videos called Uncertain         14.1%
Note: 0.976 is the mean of the per-fold AUCs, 0.949 is one AUC over all pooled out-of-fold
scores. Both are real, they measure slightly different things.

Test clips (40 unlabelled videos, scored once): 29 AI generated, 8 Uncertain, 3 Real
(p_fake from 0.189 to 0.980). The true labels are not known to us, so we report no accuracy
for them. Files: predictions.csv (submission), predictions_with_verdict.csv and
testdata_predictions.xlsx (with verdicts). The same table is on the Results page.

Robustness stress test (earlier model, 80 held-out videos): grayscale AUC 0.997, darker or
brighter 0.995 / 0.988, crop 85% 0.992, JPEG q50 / q25 0.948 / 0.894, blur 1.0 / 2.0
0.899 / 0.483. Colour and borders are not shortcuts; heavy blur removes the signal.
```

## Limitations

* Few real sources: the real class has only 4 recordings (3 seated podcasts, 1 standup show)
  against about 13 AI accounts. Everyday real videos (outdoor, phone, street, webcam) can look
  unfamiliar and be pushed toward AI or Uncertain. More varied real videos are the real fix.
* Labels unverified: they come from the folder names. A check found 8 of 312 clips, all AI
  labelled and from one account, that the model scores as strongly real. They may be mislabelled
  or genuinely hard.
* Source shift: accuracy drops on a recording source the model has not seen (rotation folds
  range from 0.941 to 1.00 AUC); the held-out 80 videos come from only 3 sources.
* Heavy blur (AUC 0.483) and strong re-encoding can shift scores; unseen AI generators may too.
* The 40 test clips are unlabelled, so test accuracy is unknown. Probabilities are estimates,
  not proof. Everything runs on CPU, so a long video takes some seconds.

## Troubleshooting

| What you see | Cause and fix |
|---|---|
| "A valid API key is required." | The key does not match what the running API loaded. Copy it again from `.env`, then restart the API (it reads `.env` only at start-up, and an exported `TRUTHLENS_USER_KEY` overrides the file). |
| "Cannot reach the TruthLens service." | The API is not running. Start it with `make api`. |
| "No trained model is available yet." | Nothing has been trained. Sign in with the admin key, then Dataset, then Train and validate. |
| `ImportError` or other errors after editing code | The UI keeps old modules in memory. Stop it and run `make ui` again. |
| Browser offers a "strong password" | The key field is a password box. Dismiss it and choose Never when asked to save. |
| Dataset page finds 0 videos | `DATA_ROOT` in `.env` does not contain `original_videos/` and `fake_reels/`. |

Run the API from the repository root, and give the keys at least 32 characters.

## Development

```bash
make lint type test cov      # ruff, mypy --strict, pytest (synthetic videos only), coverage
make verify                  # every verification gate, see docs/VERIFICATION.md
make package TEAM=Name       # submission ZIP; refuses if videos, .env or secrets are present
```

Work happens on `main`; milestones are tags (`after-0b`, `after-p0-core`, `after-p1-p2`,
`after-verify-harness`). Design and process docs are in `docs/`; extending the feature set is
described in `docs/EXTENDING.md`.

Never commit videos or `.env` (both are in `.gitignore`).
