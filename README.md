# TruthLens: Real or AI? Detecting synthetic videos

TruthLens estimates `p_fake` (0 = real, 1 = AI-generated) for a short video, gives a verdict
(Real / Uncertain / AI generated) and explains the evidence. It is an estimate, not proof.
Everything runs offline on your machine; no video, frame or feature leaves it.

How it works and why: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Requirements: Python 3.12, ffmpeg and ffprobe on the PATH (macOS: `brew install ffmpeg`), CPU only.

```bash
git clone https://github.com/srivatsa108/truthlens.git && cd truthlens
make install                                   # .venv + dependencies, including PyTorch
cp .env.example .env
```

## Train the model

```bash
.venv/bin/python scripts/get_datasets.py       # about 10 GB, into ../external
.venv/bin/python scripts/train_cnn_rnn.py --train ../external/genbuster-train \
  --test new_videos=../external/genbuster-bench/id \
  --test unseen_generators=../external/genbuster-bench/ood \
  --test newest_generators=../external/genbuster-bench/wild \
  --test other_collection=../external/deepaction
```

Training saves the model into `models/`, so the app uses it straight away, and writes the
confusion matrices to `reports/`. Add `--supplied DIR` (with `original_videos/` and
`fake_reels/`) to test on your own videos as well. `scripts/fetch_data.py` downloads other
Hugging Face or Kaggle datasets.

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

There is no login by default: every page is open to anyone who can reach the app. To require
keys, set `TRUTHLENS_AUTH_DISABLED=false` and `TRUTHLENS_USER_KEY` / `TRUTHLENS_ADMIN_KEY`
(32 characters or more) in `.env`.

**Detect:** upload a video, or paste a direct link to a video file, and read the report.
Links to web pages (YouTube, social media) do not work; only public addresses are fetched.
**Results:** confusion matrices and the other measurements for each test set, each explained on
the page. Light or dark follows your system; change it with the buttons in the menu (top right).

## Results

Model v0001, trained on 8,820 videos. "AI" here means a score of 50% or more.

| Test set | Videos (real / AI) | Accuracy | AI caught | Real wrongly flagged | ROC-AUC |
|---|---|---|---|---|---|
| Validation (held back from training data) | 480 / 500 | 93.4% | 92.2% | 5.4% | 0.985 |
| New videos, same generators | 1000 / 1000 | 78.8% | 71.2% | 13.7% | 0.883 |
| Generators not seen in training | 1000 / 1000 | 77.4% | 68.4% | 13.7% | 0.874 |
| Newest generators | 1000 / 150 | 80.5% | 42.0% | 13.7% | 0.733 |
| Another collection (DeepAction) | 100 / 600 | 40.1% | 37.3% | 43.0% | 0.432 |

**Do not rely on this model for videos from other sources.** On DeepAction it ranks videos
worse than a coin toss. On the newest generators it misses more than half of the AI clips
(the accuracy there looks high only because most of that set is real). The cause has not been
investigated.

The validation score overstates real-world accuracy: CogVideoX clips are caught 91% of the
time in validation but 52% in the separate test set. The two "generators" rows reuse the real
videos of the "new videos" row. Confusion matrices are on the Results page and in `reports/`.

## Model and data

TraceNet is our own network, trained from random weights; see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Built with Python, PyTorch, OpenCV, ffmpeg,
scikit-learn, FastAPI and Streamlit. AI coding assistants (Claude Code, Antigravity) were
used to write and review code and documents.

| Data | Use | Licence as published |
|---|---|---|
| [GenBuster-200K-mini](https://huggingface.co/datasets/l8cv/GenBuster-200K-mini) | training | MIT |
| [GenBuster-Bench](https://huggingface.co/datasets/l8cv/GenBuster-Bench) | testing | MIT |
| [DeepAction](https://huggingface.co/datasets/faridlab/deepaction_v1) | testing | AI clips CC BY 4.0, real clips Pexels licence |

The GenBuster cards give a licence and nothing else, so the rights to their real footage are
not documented. Check this before any commercial use.

## Limitations

* Only the first 2 seconds of a video are examined.
* Training covers a few generators; accuracy on others is far lower (see Results).
* A verdict is an estimate, not proof.

## Troubleshooting

| What you see | Cause and fix |
|---|---|
| "A valid API key is required." | The key does not match what the running API loaded. Copy it again from `.env`, then restart the API (it reads `.env` only at start-up, and an exported `TRUTHLENS_USER_KEY` overrides the file). |
| "Cannot reach the TruthLens service." | The API is not running. Start it with `make api`. |
| "No trained model is available yet." | Nothing has been trained. See "Train the model". |
| `ImportError` or other errors after editing code | The UI keeps old modules in memory. Stop it and run `make ui` again. |
| Browser offers a "strong password" | The key field is a password box. Dismiss it and choose Never when asked to save. |

Run the API from the repository root, and give the keys at least 32 characters.

## Development

```bash
make lint type test cov      # ruff, mypy --strict, pytest (synthetic videos only), coverage
make verify                  # every verification gate, see docs/VERIFICATION.md
```

Work happens on `main`; milestones are tags (`after-0b`, `after-p0-core`, `after-p1-p2`,
`after-verify-harness`). Design and process docs are in `docs/`; extending the feature set is
described in `docs/EXTENDING.md`.

Never commit videos or `.env` (both are in `.gitignore`).
