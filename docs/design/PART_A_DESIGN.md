## Part A: System design

### A1. Requirements that drive the design

| Source | Requirement | Design consequence |
|---|---|---|
| Brief | Probability a video is AI-generated, a three-way verdict, and the evidence | Classifier + calibrated probability + explainer |
| Brief | Videos stay private | Fully offline inference. No external AI or cloud API ever receives a video |
| Brief | 312 labeled videos (156 real, 156 fake) | Small data: hand-built features + tree ensemble beats a deep net |
| Brief | Honest evaluation; same sources must not be on both sides | Grouped cross-validation (never a random split) |
| Brief | 40 unlabeled test videos released on the event day, with a fixed submission deadline | A UI **Batch test** page that processes all 40 videos as a background job, validates the CSV and offers `predictions.csv` for download; rehearsed beforehand |
| Brief | App shows dataset summary, approach, validation results | Dedicated UI pages for each |
| You | Containers, OWASP Top 10, SOLID, PEP 8, DRY | Layered package, two-service default compose profile (hardened profile optional), security controls listed below |

### A2. Architecture

```mermaid
flowchart LR
    U[User browser] -->|HTTPS| G[Gateway: nginx, optional hardened profile<br/>TLS, headers, size limit, rate limit]
    G --> UI[UI container: Streamlit]
    UI -->|HTTP, internal network, API key| API[API container: FastAPI]
    API --> SVC[DetectionService]
    SVC --> ING[Ingest: validate, probe, sample frames]
    SVC --> FEA[Feature extractors: plug-ins]
    SVC --> MDL[Model: calibrated Random Forest]
    SVC --> EXP[Explainer: SHAP + evidence text]
    MDL --- ART[(Model volume, read-only<br/>SHA-256 verified)]
    API --> JOB[Job runner: one job at a time<br/>audit, extract, train, evaluate, batch]
    JOB --> SVC
    JOB --> FC[(Feature cache volume)]
    DATA[(Training and test folders<br/>mounted read-only)] --> JOB
```

Key idea: **one core Python package (`truthlens`) is used by the API, and the UI reaches it only through the API.** That is the DRY guarantee. There is no CLI: every function (data audit, feature extraction, training, evaluation, single detection, batch test and report export) is a UI page backed by an API endpoint and, for long tasks, a background job.

### A3. Container layout: two profiles

**Default profile (P0/P1, used for the demo): two services.** Fewer moving parts, fewer failure modes.

| Service | Image base | Exposed | Notes |
|---|---|---|---|
| `ui` | python:3.12-slim | `127.0.0.1` only (one port) | Streamlit, non-root. No ffmpeg, no model files, no data mounts. Holds **no API keys** (see A4b roles) |
| `api` | python:3.12-slim + ffmpeg | internal only | FastAPI, non-root, tmpfs for uploads, CPU and memory limits. Decoding runs in a rlimited subprocess behind the `AnalysisBackend` Protocol. Volumes: `data`, `sample`, `testdata` read-only; `models` and `features_cache` read-write (training and the registry write here); nothing persistent for uploads |

**Hardened profile (P3, optional, `docker compose --profile hardened`):** add `gateway` (nginx unprivileged, TLS, security headers, body limit, rate limit) in front of `ui`, and a `worker` (job runner and decoder) on an `internal: true` network with no egress, so `api` serves with `models` read-only and `worker` holds the write access to `models` and `features_cache`. Only build this if everything else is solid.

Build for both `linux/amd64` and `linux/arm64` (your Macs are arm64). CPU only. Do not add PyTorch unless you actually use it. Pin the OpenCV and ffmpeg versions (decoding differences break "identical results").

Known gotchas to handle once, early:
- nginx's default `client_max_body_size` is 1 MB; set it above your upload cap. Streamlit has its own upload limit; set both and the API cap consistently.
- `read_only: true` needs `tmpfs` mounts for `/tmp`, Streamlit's config and cache directories, and SHAP/numba's cache (`NUMBA_CACHE_DIR`).
- Docker Desktop's default memory can be too low for feature extraction; raise it and set per-service limits below it.
- Paths with spaces: quote them in compose and `.env`.

### A4. Request flow (single video)

1. UI sends the upload to the API with an `X-API-Key` header.
2. API validates size, extension allowlist, magic bytes, then writes to a tmpfs file with a random UUID name.
3. `ffprobe` (argv list, timeout) checks duration, resolution, frame count against caps.
4. The `WindowSampler` returns 16 evenly spaced single frames (spatial features) and 4 windows of 5 consecutive frames (temporal features); features are extracted, the model returns `p_fake`.
5. SHAP values give the top contributing features; a rule-based text generator turns them into plain-English evidence; 3 to 4 representative frames are returned as thumbnails.
6. The temp file is deleted in a `finally` block. Nothing about the video is stored.
7. A `JustificationBuilder` assembles the full justification (see A5b).
8. Response: `{p_fake, verdict, confidence_band, justification{...}, evidence[], frames[]}`.

### A4b. Everything through the UI: pages, jobs and roles

| UI page | What it does | Backend | Role |
|---|---|---|---|
| Dataset | Runs the data audit on the mounted training folder; shows class counts, metadata charts, duplicate and group findings | job `audit` | admin |
| Train and validate | Runs feature extraction, grouped CV, model comparison, calibration, robustness and faithfulness tests; shows live progress and the results tables and charts | jobs `extract`, `train`, `evaluate` | admin |
| Detect | One uploaded video: probability, verdict and the full Justification Report | `/v1/analyze` (sync, small) | user |
| Batch test | Run the 40 test videos (upload or choose the mounted test folder); progress bar; per-file status; CSV validation; **Download predictions.csv** | job `batch` | admin |
| Approach and results | Dataset summary, candidate-model comparison, "Why this model?", validation results, limitations | read-only | user |

Design rules:
- **Jobs.** The API exposes `POST /v1/jobs/{type}` (returns a job id), `GET /v1/jobs/{id}` (status, progress, log tail) and `DELETE /v1/jobs/{id}` (cancel). One job at a time, a queue limit, per-job timeouts, and the UI polls for progress, so a browser refresh never kills a run. Job state is kept in a small SQLite file or memory; job results are files in a volume.
- **No user-typed paths.** The server decides which folders exist (`data`, `testdata`). The UI only shows a dropdown of server-side options. Any file name from a request is treated as untrusted and is never used as a path.
- **Private data.** The training and test folders are read-only mounts. Videos are never uploaded through the browser for training, and never copied into images or the ZIP.
- **Roles and keys.** Two API keys exist (`USER`: Detect and results; `ADMIN`: jobs, batch, dataset, models). **The UI container never holds a key.** The person types their key into the sidebar; the UI keeps it only in session state, forwards it in the `X-API-Key` header and never logs it. The API decides the role from the key, so a visitor without the admin key cannot run Train or Batch even if the page is open. Keys come from the environment (or Docker secrets) of the API only.
- **Model freeze.** After the final model is chosen, set `MODEL_FROZEN=true`; the Train job is then refused, so the model cannot change during the demo or on test day. Batch scoring only loads the verified model.
- **Batch correctness.** The batch job continues if one file fails: it logs it, flags it in the UI and the batch report, and writes the neutral value for that file. Each original file name appears exactly once in the CSV, **exactly as supplied** (case, spaces and Unicode kept). Original names are treated as data only: they are length-limited, rejected if they contain path separators, never used to build a path or a command, escaped for HTML in the UI, and written to the CSV as plain text. A `CsvValidator` (a normal function in the core package) checks names, duplicates, row count and range before the download button appears.
- **Resilience.** Save partial results as each video finishes; a failed batch can be resumed from the feature cache. Show clear error messages in the UI without stack traces.

### A5. ML design (OWN IT)

- **Data audit first.** Count videos, durations, resolutions, fps, codecs, bitrates, file sizes per class. If metadata alone separates real from fake (very likely with scraped reels), that is a **shortcut**. Run a metadata-only model, report its score, then decide whether to drop or neutralise those features. Say this in the presentation; it is exactly what the "honest 0.70" line in the brief rewards.
- **Groups for cross-validation.** The brief hints that the same sources appear in train and test. Infer a `group_id` per video from filename patterns, resolution, fps, duration, codec and similarity of early-frame embeddings or colour statistics (cluster them). Use `StratifiedGroupKFold`. Report mean and standard deviation of ROC-AUC across folds.
- **Features** (each is a plug-in class):
  - Temporal (computed **within windows of consecutive frames**, never across evenly spaced frames): frame-difference statistics, optical-flow smoothness, flicker.
  - Frequency: FFT/DCT high-frequency energy, radial spectrum slope.
  - Noise and texture: Laplacian variance (sharpness), noise residual statistics, local binary patterns.
  - Colour: histogram statistics, saturation and brightness variance.
  - Compression: blockiness, quantisation traces.
  - Metadata: only in the "with metadata" ablation.
  - No pretrained detectors, embeddings or external datasets: the brief says to develop and evaluate **using only the supplied training data**. (Confirm with the instructor before changing this.)
- **Content EDA (part of the 25% for Data Preparation and Analysis).** After feature extraction: per-feature distributions by class, a univariate ROC-AUC and effect size (Cohen's d) per feature, a correlation or redundancy check (cluster near-duplicate features), near-constant and NaN checks, and the unreadable-file list. Plain-language findings go in `docs/EVALUATION.md`.
- **Feature hypothesis log.** `docs/FEATURE_HYPOTHESES.md` is written **before** modelling: for every feature family, why an AI video should differ, the expected direction, and later the evidence (univariate AUC, ablation drop, SHAP rank). This is the spine of Problem Understanding and of the Feature Catalogue.
- **What is reported versus what ships.** Nested grouped CV produces the numbers we report. The shipped model is then fitted once on all 312 videos with the hyperparameters the CV chose; its calibrator is fitted on the out-of-fold predictions; the percentile tables and the novelty model use all 312. The manifest records both. The report states this clearly so nobody confuses the estimate with the shipped object.
- **Leakage-safe preprocessing.** Before extracting features, detect and crop letterbox bars, watermarks, logos and platform overlays (for example fixed-corner regions), and resize every video to one working resolution. This stops the model from learning "has a TikTok logo" or "is 1080x1920" instead of real signal.
- **Robustness test.** Re-evaluate the saved model on perturbed copies of the validation folds (re-encode at lower bitrate, resize, crop, blur, add noise) and report the AUC drop. A fake that fools the detector after one re-encode is a finding to state, not hide.
- **Models.** Logistic regression baseline, Random Forest main, optionally gradient boosting for comparison. Justify the choice with the grouped-CV numbers.
- **Model selection and justification (OWN IT, 15% of the marks).** Treat "Random Forest" as a hypothesis to test, not a foregone conclusion. Compare candidates under the same grouped CV and the same features, then justify the winner with evidence:

  | Candidate | Why include it | Expected weakness here |
  |---|---|---|
  | Logistic regression | Simple, interpretable baseline; shows how much is linearly separable | Misses non-linear interactions between features |
  | Single decision tree | Fully readable rules; the starting point for the forest | High variance: small data changes give very different trees; overfits 312 videos easily |
  | **Random Forest** | Bagging averages many trees and cuts variance; needs no feature scaling; handles mixed-scale, non-linear features; out-of-bag score gives a free sanity check; works well on small tabular data; very fast and exact SHAP (`TreeExplainer`); CPU only | Slower with many trees; cannot extrapolate to a brand-new generator; less readable than one tree |
  | Gradient boosting | Often slightly more accurate on tabular data | More hyperparameters, easier to overfit with 312 samples, less stable under grouped CV |
  | SVM / kNN (optional) | Classic baselines | Need scaling, no native feature importance, kNN suffers in high dimensions |
  | Deep network (CNN / video transformer) | State of the art on large data | Needs far more than 312 videos, GPU-hungry, heavy containers, harder to explain, and the brief limits us to the supplied data |

  Decide by these criteria, in order: (1) grouped-CV ROC-AUC mean and spread, (2) stability across folds and seeds, (3) calibration quality, (4) explainability with SHAP, (5) CPU speed and container size, (6) robustness under the perturbation test. Write the decision in `docs/MODEL_SELECTION.md` and show it on the app's Approach page. **If another model wins on the numbers, say so and use it.** The justification has to match the evidence; a judge will ask "why not boosting?" or "why not a CNN?".
- **Statistical rigour (A5c).** With 312 videos every score is uncertain, so report it that way:
  - **Nested cross-validation:** hyperparameters are chosen in an inner grouped loop; the outer folds are used only for reporting.
  - **Repeated grouped CV** (different seeds) plus **bootstrap 95% confidence intervals** for ROC-AUC, PR-AUC and the confusion matrix.
  - **Permutation test:** shuffle labels many times, rerun the pipeline, and report the p-value of the real AUC against chance.
  - **Leave-one-group-out check** on the largest groups to show cross-source generalisation, the case the brief warns about.
  - **Metadata decision rule (decide now):** the primary model uses content features only; metadata features appear only in an ablation. If metadata alone separates the classes strongly, say so in the report and the presentation; do not silently use it.
  - **Output hygiene:** clip `p_fake` to the configured range (default 0.02 to 0.98) so one confident mistake cannot dominate a ranking or log-loss score; a file that fails processing is flagged in the UI, written with the neutral value and listed in the batch report.
  - **SHAP on the right object:** explain the underlying fitted forest (not the calibration wrapper) and test that base value plus SHAP contributions equals the raw model output; map the explanation to the calibrated probability by a documented monotonic step.
  - **Ablation:** remove each feature family in turn (grouped CV) and show the drop in AUC; this is also your Feature Catalogue evidence.
  - **Failure gallery:** for validation videos show true positives, false positives, false negatives and "uncertain" cases with their SHAP evidence and a one-line honest reason for each error; use synthetic stand-ins for slides, not the private videos.
- **Calibration** of probabilities with isotonic or Platt scaling, fitted inside the CV loop on out-of-fold predictions.
- **Verdict bands** from the config file, tuned on out-of-fold predictions: for example `p < 0.35` likely real, `0.35 to 0.65` uncertain, `p > 0.65` likely AI. Report what fraction of videos land in "uncertain".
- **Explainability.** SHAP `TreeExplainer` for global importance (summary plot) and per-video explanation (waterfall or top-5 bar). Add Grad-CAM only if you use a CNN. Translate the top features into sentences, for example "unusually smooth inter-frame motion pushed the score towards AI".
- **Limitations to state.** Small dataset, possible source bias, new generators not in training, compression and re-upload change the signal, the tool gives probabilities and not proof.

### A5b. Justification engine: every result must explain itself (OWN IT)

Each analysed video gets a **Justification Report** with five layers, answering "why this verdict, how sure, and why should I trust the tool":

1. **Verdict and number.** `p_fake`, the verdict band, and the uncertainty band (for example from the spread of the individual trees' votes and the calibration curve). Never show a verdict alone.
2. **Evidence for the verdict.** Top 5 SHAP features pushing towards the verdict, each with: plain-English sentence, the video's value, and **where it sits against the training data** (for example "noise level is lower than 92% of real training videos and higher than 15% of fake ones"). Add the 3 to 4 frames where the signal is strongest, labelled with the reason.
3. **Counter-evidence.** Top 3 features pushing the other way. A fair explanation shows what argues against the verdict, and it explains "uncertain" results.
4. **Reliability checks.**
   - *Similarity to training data:* a novelty score (for example IsolationForest or Mahalanobis distance on the feature vector, fitted on the training folds). If the video looks unlike anything seen in training, warn "outside what this model has seen; treat as unreliable".
   - *Quality warnings:* very short, very low resolution, heavy compression, mostly static scene, no motion.
   - *Stability (on demand, a button, off by default in the batch job because it multiplies compute 3 to 5 times):* re-score a few mild perturbed copies of the frames (small crop, small re-encode); if the verdict flips, report it as unstable.
   - *Calibration statement:* "among training videos scored near this value, about X% were actually fake (out-of-fold)".
5. **Model-level justification.** A short link to why this algorithm was chosen (MODEL_SELECTION.md), the grouped-CV score, and the known limitations.

Also include a **"What would change the verdict?"** line using a simple counterfactual on the top features (for example "a higher inter-frame motion variance would move this towards real"), clearly worded as model behaviour and not proof.

**Faithfulness test:** to prove the explanations are honest, run a deletion test on the validation data (neutralise the top-k SHAP features and show the predicted probability drops as expected), and report it in `docs/EVALUATION.md`.

**Exports:** a downloadable HTML or PDF justification report generated from a fixed template with all dynamic text escaped (no raw HTML from user data), containing no video, only thumbnails, numbers and text.

### A6. Security design: OWASP Top 10 mapping

The categories below use the 2021 names (A01 to A10). If your instructor uses a newer edition, ask the AI to re-map to it; the controls stay the same.

| OWASP | Risk in this app | Control to implement and test |
|---|---|---|
| A01 Broken Access Control | Anyone can call the API; one user reads another's result; path traversal | API key required on every route; no endpoint lists or fetches stored files; no file ever served from disk; server-generated UUID file names only; deny by default |
| A02 Cryptographic Failures | Secrets in code; plain HTTP | Secrets only from environment or Docker secrets; `.env` in `.gitignore`; TLS at the gateway; HSTS; constant-time key compare |
| A03 Injection | Shell or `ffmpeg` command injection through filenames; unsafe deserialisation | Never use `shell=True`; pass argv lists; never pass user filenames to any command; no `pickle` from untrusted input; validate all input with Pydantic models |
| A04 Insecure Design | Resource exhaustion by huge or malicious videos | Threat model document (STRIDE); caps on file size, duration, resolution, frame count; processing timeout; concurrency limit; rate limiting |
| A05 Security Misconfiguration | Debug mode, open CORS, root containers | Non-root user, read-only root FS, `cap_drop: ALL`, `no-new-privileges`, tmpfs, resource limits; CORS allowlist; hidden server banners; security headers (CSP, X-Content-Type-Options, X-Frame-Options, Referrer-Policy); error responses with no stack traces |
| A06 Vulnerable and Outdated Components | Old libraries and base images | Pinned versions with hashes; `pip-audit` and `trivy` in the Makefile and CI; Dependabot config |
| A07 Identification and Authentication Failures | Weak or leaked API key; brute force | Long random key; rate limit and lockout on failures; no default credentials; no key in URLs or logs |
| A08 Software and Data Integrity Failures | Tampered model file; unsafe model loading | Store a SHA-256 of the model artifact in config and verify before loading; load only from the read-only volume; prefer a safe format (for example `skops` or ONNX) over raw pickle; pin base image digests |
| A09 Security Logging and Monitoring Failures | No audit trail; sensitive data in logs | Structured JSON logs with request ID, status, latency, verdict; never log video content, keys or full file names; log auth failures and rate-limit hits |
| A10 Server-Side Request Forgery | App fetching URLs | **Do not** implement "analyse a video from a URL". Upload only. If ever added, use an allowlist and block private IP ranges |

Extra controls because this is a security tool (trust in its verdicts matters):

- **Secure SDLC gates** in `make security`: `gitleaks` (secrets), `bandit` and `semgrep` (SAST), `pip-audit` (dependencies), `trivy` (images and config), SBOM generation (`syft` or `cyclonedx-py`), and a pre-commit hook that runs ruff, mypy and gitleaks.
- **Isolation.** Decoding runs only in the analysis backend (a rlimited subprocess in the default profile, the sandboxed worker in the hardened profile), never in the UI or gateway. The UI container has no ffmpeg, no model files and no keys.
- **Network policy.** Default profile: only the UI port is published, bound to `127.0.0.1`; `api` is on an internal network. Hardened profile: only the gateway publishes a port and `worker` has no egress.
- **Model integrity and honesty.** Signed or hashed model artifacts, model card in `docs/MODEL_CARD.md` (data, metrics, limits), and the UI always shows the "estimate, not proof" disclaimer. Never display a verdict without its probability and uncertainty band.
- **Evasion awareness.** Document that attackers can re-encode, crop or add noise; show the robustness-test results (see A5).
- **Privacy.** No video, frame or feature is stored or sent out; thumbnails returned to the user exist only in the response; logs hold no content.

Extra upload hardening: verify magic bytes (not just extension), decode with a time limit and memory limit, reject files with multiple or odd streams, remove all uploaded data in `finally`, and decode only in the analysis backend (never in the UI).

### A7. Code-quality rules (SOLID, PEP 8, DRY)

- **S**: one reason to change per class (`FrameSampler`, `FrequencyFeatureExtractor`, `ShapExplainer`, `VideoValidator` are separate).
- **O**: add a new feature by creating a new extractor class and registering it; no edits to the pipeline.
- **L**: any `FeatureExtractor` or `Classifier` implementation can replace another without breaking callers.
- **I**: small `Protocol` interfaces (`FeatureExtractor`, `Classifier`, `Explainer`, `ModelStore`) instead of one large base class.
- **D**: `DetectionService` depends on those protocols; concrete classes are wired in one composition root (`bootstrap.py`).
- **PEP 8 and typing**: `ruff` (lint + format), `black` compatible line length 88, full type hints checked with `mypy --strict` on the core package, docstrings on public functions.
- **DRY**: one config module (Pydantic settings), one logger setup, one error hierarchy, one place that maps SHAP features to sentences, one pipeline used by every API endpoint and background job.

### A7b. Local project folder and data layout (observed on the team's machine)

```
Hackathon - truLens/            <- project root (note: spaces and mixed case in the name)
├── TruthLens VS Code Prompt.md
├── sample/                      <- supplied Sample.zip (6 videos)
│   ├── Real/real_01.mp4 ... real_03.mp4
│   ├── AI/ai_01.mp4 ... ai_03.mp4
│   └── labels.csv               <- header: filename,label,label_id  (Real = 0, AI = 1)
├── data/                        <- training videos, merged from the five ZIPs (to be added)
│   ├── original_videos/         <- 156 real  (label 0)
│   └── fake_reels/              <- 156 AI    (label 1)
├── testdata/                    <- the 40 unlabeled videos, added when they are released
└── truthlens/                   <- the code repo (git); contains no videos
```

Facts from the sample (use them as defaults, then confirm on the full training set in the data audit):
- Every sample video is 10.0 s, 720x1280 (portrait), 30 fps, 300 frames, H.264. Resolution, fps, duration and codec are identical across real and AI, so they are unlikely shortcuts here; **bitrate and file size do vary** (about 0.6 to 2.4 Mbit/s) and must be checked as a shortcut in the audit.
- Label convention: `label_id` 1 means AI (the positive class for `p_fake`), 0 means real.
- The path contains spaces and a capital letter: never hard-code it, never build shell strings, always use `pathlib.Path` and argv lists, and read the root from a `PROJECT_ROOT` or `DATA_ROOT` setting in `.env` (quoted in compose).
- Ignore OS metadata files (`.DS_Store`, `._*`, `Thumbs.db`) when discovering videos; only allowlisted video extensions count.

### A8. Repository layout

```
truthlens/
├── pyproject.toml          # deps pinned, ruff, mypy, pytest config
├── Makefile                # make lint type test security build up down package
├── docker-compose.yml
├── .env.example            # no real secrets
├── .gitignore  .dockerignore   # exclude data/, models/, *.mp4, .env
├── docker/                 # api.Dockerfile ui.Dockerfile nginx.conf
├── src/truthlens/
│   ├── config.py
│   ├── errors.py
│   ├── logging_setup.py
│   ├── bootstrap.py        # composition root (dependency injection)
│   ├── domain/             # models.py (dataclasses), interfaces.py (Protocols)
│   ├── ingest/             # validator.py, probe.py, sampler.py
│   ├── features/           # base.py, registry.py, temporal.py, frequency.py,
│   │                       # noise.py, color.py, compression.py, metadata.py
│   ├── modeling/           # grouping.py, cv.py, trainer.py, calibration.py, store.py
│   ├── explain/            # shap_explainer.py, evidence_text.py, frame_picker.py
│   ├── services/           # detection_service.py
│   ├── api/                # main.py, routes.py, schemas.py, security.py, middleware.py
│   └── jobs/               # runner.py, store.py, audit_job.py, extract_job.py,
│                           # train_job.py, evaluate_job.py, batch_job.py, csv_validator.py
├── ui/                     # app.py, pages/ (summary, approach, validation, detect)
├── tests/                  # unit, security, api, jobs tests
├── docs/                   # SYSTEM_DESIGN.md, THREAT_MODEL.md, EVALUATION.md,
│                           # MODEL_SELECTION.md, MODEL_CARD.md
├── README.txt              # required by the brief
└── predictions.csv         # produced on the day
```

### A9. Priority tiers (what to build first, what to defer)

No dates here: order the work by tier. Finish a tier before starting the next.

| Tier | Scope | Marks it protects |
|---|---|---|
| **P0 Must** | Data audit and grouping, preprocessing, features, grouped-CV comparison, calibrated model, SHAP Justification Report, Detect page, Batch test page with validated `predictions.csv`, README.txt, ZIP | Data Prep 25%, Model 15%, Performance 10%, Explainability 15%, Product 15% |
| **P1 Should** | Day-of flexibility (A9b, Prompt 13), statistical rigour (A5c), security basics (upload limits, no shell, sidebar API key, non-root containers, default two-service compose), logic tests, failure gallery, ablation, Problem Understanding page, presentation script | Problem Understanding 10%, Presentation 10%, quality |
| **P2 Nice** | Verification loop (Part D), stress tests, performance pass, Feature Catalogue and Model Report Word documents | Evidence of quality |
| **P3 Defer** | Hardened profile (gateway with TLS, worker with no egress), soak test, remaining Word documents | Only if everything above is solid |

### A9b. Built to change: day-of change points (no code edits needed)

The app is designed so the team can adapt it to what the final data shows using the UI and one config file, not by rewriting code. Everything below is configuration or a UI action, with tests.

| What may need changing | How (no code edits) | Guard |
|---|---|---|
| Which feature families are used | `config/truthlens.toml` `[features] enabled = [...]`; the Train page shows the list with checkboxes | Feature cache keyed by extractor name, version and parameters, so only changed features are recomputed |
| Metadata features on or off | `[features] use_metadata = false` (default false) | Ablation table shows both |
| Sampling (`spatial_frames`, `windows`, `window_len`), working resolution, crop rules | `[ingest]` settings | Cache keys include the sampler parameters, so only affected features recompute |
| Model type and hyperparameters | `[model] candidates = [...]`, `[model.rf] n_estimators, max_depth, ...` | Same grouped CV for every candidate |
| Grouping method and number of groups | `[cv] grouping = "metadata_cluster" or "filename" or "manual"`, `n_groups`, `n_splits`, `n_repeats` | Split-integrity test runs before training |
| Verdict thresholds, probability clip range | `[verdict] low, high` and `[output] clip_min, clip_max` | Recomputed from out-of-fold predictions; shown with the numbers behind them |
| Upload and job caps | `[limits]` | Security tests read the same values |
| Retrain after a data or feature change | Train page, admin role, creates a **new model version** | Never overwrites the old one |
| Switch or undo the model | Model registry page: **Promote** and **Rollback** | Quick-verify shown before promote |
| Rebuild documents and figures | Docs page, background job | G15 check |

Design rules:
- **One typed config.** `config/truthlens.toml` is the single place for all tunables, loaded by Pydantic settings, overridable by environment variables, validated at start-up (unknown keys rejected). The UI shows the effective config (secrets hidden) and a hash of it.
- **Versioned model registry.** `models/v0001/`, `v0002/`, ... each with `model.skops`, `manifest.json` (SHA-256, feature list and versions, config snapshot, data file hashes, grouped-CV metrics with confidence intervals, thresholds, seed, created time), and the stored quantiles and novelty model. A `current` pointer plus an audit log of every promote and rollback.
- **Promote gate.** Promoting a version runs a quick verify (split integrity, shuffled-label control, sample smoke test, CSV validator, SHAP sum check) and shows the results; promote is refused if any fails.
- **Freeze.** `MODEL_FROZEN=true` blocks Train; unfreezing needs the admin key plus a typed confirmation phrase, and is logged.
- **Deterministic.** All seeds come from config; two runs on the same data and config give identical results.
- **Plug-in everywhere.** A new feature extractor, model candidate or gate is one new class plus a registry entry (Open/Closed), with a template and a test scaffold in `docs/EXTENDING.md`.

### A9c. Effort budget and stop rules (no rabbit holes on videos or models)

**Videos**
- Never hand-fix, re-encode, trim or relabel individual videos. The automatic pipeline handles everything.
- **Unreadable or corrupt files:** the audit quarantines them automatically (listed with the reason), they are excluded from training, and the count is reported. If more than 5% of a class is unreadable, check the decoder setup once; do not repair files by hand.
- **Odd videos** (different length, resolution, orientation): handled by the preprocessor and never removed by hand; outliers are flagged by the novelty score and kept.
- **Duplicates and near-duplicates:** put in the same group automatically, not deleted.

**Models**
- **Fixed candidate list:** logistic regression, decision tree, Random Forest, gradient
  boosting, MLP, and an equal-weight soft-voting ensemble of all five base models. No new model families.
- **Fixed search budget:** at most 20 random-search configurations per tree-based candidate, in the inner grouped loop; never re-run a search after looking at the outer results.
- **Feature rounds:** build the planned families once; at most 2 follow-up rounds, each tied to a written hypothesis in `FEATURE_HYPOTHESES.md`; then stop adding features.
- **Tie-break:** if two candidates are within one fold standard deviation, choose the simpler, faster and more explainable one (normally Random Forest).
- **Sanity floor:** if grouped-CV ROC-AUC is below 0.60, do one diagnosis pass (label mapping, grouping, decode errors, NaN features, leakage controls), then report honestly. Do not tune blindly.
- **Accept the result:** a modest, honest score with its confidence interval and a clear explanation is the target; the brief says it can beat a leaky 0.99.
- **Loops:** the verification loop stops after 5 iterations on the same gate.

### A10. Inspiration from existing projects (ideas only, no code copied)

Existing open-source work informed the design. We borrow ideas, not code; check licences, and cite them in the README.

| Project (idea source) | What we borrow | Where it shows up |
|---|---|---|
| DeepShield (offline, explainable, Streamlit + FastAPI) | Fully offline inference, visual explanation next to the verdict, UI + API split | A2, A3, Prompt 5 |
| DeepSafe (detectors as separate services) | Isolated services behind an internal network | A3 `worker`, A6 isolation |
| DeCoF (temporal frame consistency) | Temporal-artifact features such as frame-difference statistics, flicker and optical-flow smoothness | A5 features, Prompt 3 |
| CakeLens (crop to avoid leakage from logos and overlays) | Border, logo and watermark cropping, resolution normalisation | A5 leakage-safe preprocessing, Prompt 3 |
| Starter projects that say "a score is not proof" | Honest limitations and disclaimer in the UI | A6, Prompt 5 |
| AIGVDBench and GenVidBench (cross-generator evaluation) | Evaluate on unseen sources; state that new generators can break the model | A5 grouping, robustness test, limitations |

Not borrowed: pretrained third-party detectors, since the brief limits development to the supplied training data.

---

