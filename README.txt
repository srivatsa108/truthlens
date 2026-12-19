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
Python 3.12, OpenCV (headless), NumPy, SciPy, scikit-learn, SHAP, FastAPI, Streamlit, ffmpeg,
Docker, ruff, mypy, pytest. Exact versions: requirements.txt (with hashes).
AI coding assistant: Claude Code was used to write and review code and documents; the team is
responsible for, and can explain, every design decision (see docs/TEACHBACK.md).
No pretrained detectors, embeddings or external datasets were used.

APPROACH
--------
1. Data audit: counts, durations, resolutions, fps, codecs, bitrates; unreadable files are
   quarantined automatically; duplicates and near-duplicates found by file hash and
   perceptual hash; a source group is inferred for every video.
2. Shortcut check: a metadata-only model shows whether file properties alone separate the
   classes. The primary model uses content features only; metadata appears only in the
   baseline and the ablation.
3. Preprocessing that avoids leakage: crop letterbox bars and a border strip, remove static
   corner overlays (logos), resize to one working resolution.
4. Features (plug-in classes): temporal (inside windows of consecutive frames), frequency,
   noise and texture, colour, compression. See docs/FEATURE_HYPOTHESES.md.
5. Validation: StratifiedGroupKFold, repeated, never a random split; nested for anything
   chosen by search; calibration on out-of-fold predictions.
6. Model comparison on identical features and folds: logistic regression, decision tree,
   Random Forest, gradient boosting. Decision rules are in docs/MODEL_SELECTION.md.
7. Explanations: SHAP on the fitted model, plain-English evidence, percentiles against
   training data, novelty and quality checks, stability check on demand.

RESULTS
-------
Pending completion after training on the supplied data:
  Grouped-CV ROC-AUC (nested, 95% CI): not generated yet
  Metadata-only baseline (shortcut check): not generated yet
  Permutation-test p-value: not generated yet
  Share of videos in the "uncertain" band: not generated yet
  Verdict thresholds (from out-of-fold predictions): not generated yet

LIMITATIONS
-----------
Small dataset and possible source bias; generators not in the training data can fool the
model; compression and re-upload change the signal; probabilities are estimates, not proof.
The corner-overlay remover assumes a logo is static while the scene moves. Robustness numbers
are in docs/EVALUATION.md. This tool should assist a human decision, not replace it.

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
