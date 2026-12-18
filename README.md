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
