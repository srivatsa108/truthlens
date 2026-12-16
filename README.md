# TruthLens: Real or AI? Detecting synthetic videos

TruthLens estimates `p_fake` (0 = real, 1 = AI-generated) for a short video, gives a verdict
(likely real / uncertain / likely AI) and explains the evidence. It is an estimate, not proof.
Everything runs offline on your machine; no video, frame or feature leaves it.

The full submission readme (approach, results, limitations, security) is `README.txt`.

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

## Using it

Type a key in the sidebar (it is kept in the browser session only).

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
