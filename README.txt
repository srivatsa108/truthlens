TruthLens: Real or AI? Detecting synthetic videos
=================================================

Team:     Gradient Debuggers
Members:  Srivatsa Shashikumar Rao (PES1PGX25CS072)
          V Bhargavaramakrishna (PES1PGX25CS076)
Contact:  Institutional email to be completed at submission

WHAT IT DOES
------------
TruthLens takes a short video and returns:
  * p_fake: the estimated probability (0 to 1) that it is AI-generated,
  * a verdict: Real, Uncertain, or AI generated,
  * a Justification Report: the evidence for the verdict, the evidence against it,
    where the video sits against the training data, reliability checks, and why this
    model was chosen.
It is an estimate, not proof. Everything runs offline on this machine. No video, frame
or feature is sent to any external service.

SETUP (Python 3.12, CPU only)
-----------------------------
1. Create the environment and install the pinned dependencies:
       make install
   (or: python3.12 -m venv .venv && .venv/bin/pip install --require-hashes -r requirements.txt
        && .venv/bin/pip install --no-deps -e .)
   ffmpeg and ffprobe must be on the PATH (macOS: brew install ffmpeg).
2. Create two API keys and a .env file (never share or commit .env):
       python -c "import secrets; print(secrets.token_urlsafe(32))"      # run twice
       cp .env.example .env     # then set TRUTHLENS_USER_KEY and TRUTHLENS_ADMIN_KEY
   Put the supplied videos OUTSIDE this folder and point the paths in .env at them:
       data/original_videos  (156 real)     data/fake_reels  (156 AI)
       sample/               (Real/, AI/, labels.csv)
       testdata/             (the 40 unlabeled videos, on the event day)
   Quote paths that contain spaces. Names may be plain (DATA_ROOT) or prefixed (TRUTHLENS_DATA_ROOT).

RUN
---
Option A, containers (default profile: two services, UI on 127.0.0.1 only):
       make build && make up          then open http://127.0.0.1:8501
Option B, local processes:
       set -a; source .env; set +a
       make api        # terminal 1 (port 8000 must be free)
       make ui         # terminal 2, then open http://127.0.0.1:8501
Type your key in the sidebar. The USER key unlocks Detect and Approach and results.
The ADMIN key also unlocks Dataset, Train and validate, Batch test, and Models and settings.
There is no command-line interface: every function is a page.

ORDER OF USE
------------
 1. Dataset            -> Run data audit        (counts, quarantine, groups, shortcut check)
 2. Train and validate -> Extract features, Train model, Run intervals/permutation/ablation
 3. Detect             -> upload one video, read the Justification Report
 4. Batch test         -> choose testdata, Run batch, Download predictions.csv
 Optional: the robustness job (re-encode/resize/crop/blur/noise) from the API:
 POST /v1/jobs/robustness with the admin key (a "limit" parameter caps the number of videos).

predictions.csv has the header "filename,p_fake", one row per test video, the file name
exactly as supplied, p_fake in [0, 1] clipped to [0.02, 0.98]. The download button appears
only after the built-in validator passes (names, duplicates, row count, range).

TOOLS USED
----------
Python 3.12, PyTorch and torchvision (frozen EfficientNet-B0 and ViT-B/16 ImageNet weights,
SHA-256 verified), OpenCV (headless), NumPy, SciPy, scikit-learn (StandardScaler, logistic
regression, Platt calibration), SHAP, Grad-CAM (custom PyTorch), FastAPI, Streamlit, Altair,
openpyxl, ffmpeg and ffprobe, Docker, ruff, mypy, pytest. Exact versions: requirements.txt.
AI coding assistants (Claude Code, Antigravity) were used to write, review and verify code and
documents; the team owns and can explain every design decision (see docs/TEACHBACK.md).
Frameworks and what each is used for:
  PyTorch + torchvision   frozen EfficientNet-B0 and ViT-B/16 feature extraction, Grad-CAM
  scikit-learn            StandardScaler, logistic regression, Platt calibration, grouped CV
  FastAPI                 the local API (jobs, roles, model registry)
  Streamlit + Altair      the web UI and charts
  OpenCV, ffmpeg/ffprobe  frame sampling and video checks
  SHAP                    feature-attribution checks
  Docker                  containers, no network, non-root
  pytest, ruff, mypy      tests, lint, strict typing
The pretrained backbones are used only as frozen feature extractors. The classifier head,
calibration, novelty check, thresholds and Grad-CAM layer are trained and built by us using ONLY
the supplied 312 training videos (no external video data).

APPROACH
--------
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

RESULTS
-------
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

LIMITATIONS
-----------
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

SECURITY
--------
OWASP Top 10 controls and their tests are mapped in docs/design/PART_A_DESIGN.md (A6) and
docs/THREAT_MODEL.md. Highlights: two API-key roles with constant-time comparison and lockout;
upload allowlist, magic bytes and size, duration, resolution and frame caps; no shell and no
user-supplied file name ever reaches a command or a path; decoding only in a resource-limited
subprocess; SHA-256 verified model files in a safe format (skops); non-root, read-only
containers with all capabilities dropped; no URL fetching; logs hold no keys or file names.

DEVELOPMENT PROCESS
-------------------
Prepared before the event (generic scaffolding, no supplied data): the UI shell, security
baseline, job and configuration framework, model registry, test harness, synthetic-video test
generator, and the container files. Done with the supplied data on the day: the data audit,
features, grouping, model comparison, thresholds, final model and predictions.csv. The git
history is timestamped; work is on a single main branch with a tag per milestone.
Pre-event coding rules are to be confirmed with the instructor.

SCREENSHOTS
-----------
Put screenshots in screenshots/ before packaging: Dataset page, Train and validate results,
a Detect result with the Justification Report, and the Batch page after validation passes.

PACKAGING
---------
       make verify && make package TEAM=Gradient_Debuggers
(make verify runs the gates described in docs/VERIFICATION.md; add WITH_DOCS=1 after training.)
The script refuses to build the ZIP if a video, .env file or secret-like text is present.
Do not include the supplied videos in the ZIP.
