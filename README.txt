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
  * a verdict: likely real, uncertain, or likely AI,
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
Python 3.12, PyTorch, torchvision (frozen EfficientNet-B0 ImageNet weights, SHA-256 verified),
OpenCV (headless), NumPy, SciPy, scikit-learn, SHAP, Grad-CAM (custom PyTorch), FastAPI,
Streamlit, Altair, openpyxl, ffmpeg, Docker, ruff, mypy, pytest.
Exact versions: requirements.txt (with hashes).
AI coding assistants (Claude Code, Antigravity) were used to write, review and verify code and
documents; the team owns and can explain every design decision (see docs/TEACHBACK.md).
Pretrained ImageNet backbone (EfficientNet-B0) is used strictly as a frozen feature extractor;
the final classifier head, calibration, novelty check and Grad-CAM explanation layer are trained
and built by our team using ONLY the supplied 312 training videos (zero external video datasets).

APPROACH
--------
1. Data audit: 312 videos (156 real across 4 recordings, 156 AI across ~13 accounts),
   0 quarantined, 1 near-duplicate AI pair merged into one group, 6 sample clips confirmed
   identical to training clips.
2. Shortcut check: metadata-only model gets ~0.71 AUC — file metadata is excluded from the
   primary model and kept only as an ablation/shortcut check.
3. Honest split design (never random!):
   * Fixed held-out test sources: TEST_SOURCES (80 videos: standup_harshgujral, alvaya, thomas),
     never trained or tuned on.
   * 4-fold leave-one-real-source-out rotation across all 312 videos (no source straddles folds).
4. Model comparison (identical splits & held-out evaluation):
   * Classical hand-crafted baselines (32 content features: temporal, frequency, noise, colour,
     compression): Logistic, Decision Tree, Random Forest, Gradient Boosting, MLP.
   * CNN v1: from-scratch FrameCNN (16 frames, 160 px).
   * CNN v2a / v2b: frozen EfficientNet-B0 + mean-pool logistic / small GRU head.
   * CNN v3: frame-wise L2 norm + source-balanced sample weights + inner source-grouped CV
     regularisation (alpha) + monotonic Platt calibration.
   * CNN v4: aspect-preserving 2-crop 224 px EfficientNet-B0 embeddings.
   * Shipped v0003 (multiscale): concatenates 160 px global + 2-crop 224 px frozen EfficientNet-B0
     embeddings with the v3 recipe and a fixed cross-source novelty threshold (p5 = 0.440).
5. Explainability:
   * Exact Grad-CAM overlays on EfficientNet-B0's final conv block weighted by our trained
     logistic head (warm/red regions pull toward the frame's predicted class).
   * Per-frame AI probability timeline (16 frames), bootstrap uncertainty band, cross-source
     novelty warning, and clean HTML / Excel exports.

RESULTS (same 80 held-out videos & 4-fold leave-one-real-source-out rotation)
----------------------------------------------------------------------------
  Model                                 | Held-out 80 AUC | Rotation AUC (mean ± std) | Notes
  Metadata only (shortcut check)        | --              | 0.71 (audit)              | excluded from main model
  Hand-crafted · Logistic               | 0.981           | 0.941 ± 0.079             | high variance across sources
  Hand-crafted · Random Forest          | 0.439           | 0.910 ± 0.091             | overfits recording style
  Hand-crafted · Gradient Boosting      | 0.254           | 0.846 ± 0.200             | fails on unseen source
  Hand-crafted · Decision Tree          | 0.500           | 0.820 ± 0.191             | unstable
  CNN v1 (from scratch FrameCNN)        | 0.781           | 0.803 ± 0.086             | memorises 232 clips
  CNN v2b (EfficientNet-B0 + GRU)       | 0.711           | 0.749 ± 0.158             | sequence head overfits
  CNN v2a (EffNet-B0, C=0.01, uncal)    | 0.992           | 0.937 ± 0.041             | Acc@0.5 only 0.512 (shift)
  CNN v3 (L2 + src-bal + Platt, v0001)  | 0.993           | 0.958 ± 0.028             | Acc@0.5 0.738, OOF Acc 0.869
  CNN v4 (2-crop 224 px)                | 0.994           | 0.955 ± 0.027             | Acc@0.5 0.938 (0.960 w/ L2)
  Shipped v0003 (160+2crop224, v5)      | 1.000           | 0.970 ± 0.024             | Acc@0.5 0.875, OOF Acc 0.885, Brier 0.090

  Robustness stress test (v3 head on 80 held-out videos):
    grayscale: AUC 0.997 (not a colour shortcut)   darker/brighter: 0.995 / 0.988
    hflip_tta: AUC 0.996                           crop 85%: 0.992 (not a border shortcut)
    jpeg q50/q25: 0.948 / 0.894                    blur 1.0 / 2.0: 0.899 / 0.483 (detail-driven)

  Model registry: versions v0001 (v3), v0002 (multiscale), v0003 (multiscale + cross-source
  novelty cut 0.440, current). All verified with SHA-256 on every load; skops format, no pickle.

LIMITATIONS
-----------
The supplied real training class contains only 4 recordings (3 seated podcasts + 1 standup show)
versus ~13 AI accounts. As a result, everyday real-world videos outside those scenes (outdoor,
phone vlogs, street, webcam) can still look unfamiliar and shift toward AI; the honest long-term
fix is adding diverse real-world recordings. Heavy blur (sigma 2.0) collapses the signal to
chance (0.483), proving reliance on fine visual detail. New unseen generators and heavy social
re-encoding can also shift scores. Probabilities are estimates, not proof.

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
