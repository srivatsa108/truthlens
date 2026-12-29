# TruthLens: Real or AI? Detecting synthetic videos

TruthLens estimates `p_fake` (0 = real, 1 = AI-generated) for a video or image, gives a verdict
(likely real / uncertain / likely AI) and explains the evidence. It is an estimate, not proof.
The model is our own, trained from random weights, and runs on your own machine or server; no
video, image or frame is sent to anyone else.

How it works and why: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Licence:
[Apache-2.0](LICENSE). What the model can and cannot do: [MODEL_CARD.md](MODEL_CARD.md).

Two promises are checked by tests: the model stays about a million parameters, and a file you
upload is analysed without any network connection. When a sampled part of a video is over the AI
line, its time range is listed, even if the video as a whole is not called AI.

## Help wanted

**The open problem:** the model misses most AI video from generators it has not seen. On 1,036
such videos it called 63% real. If you want to help with that:

1. Open an issue with a public link to a video it gets wrong, the true answer and how you know it.
2. Point us to real phone footage or new generators that may be shared, for testing.
3. Try a training idea. [docs/PLAN.md](docs/PLAN.md) lists what has been tried and the rule for
   keeping a change.

See [CONTRIBUTING.md](CONTRIBUTING.md) before you start. The trained weights are not in this
repository, so train a model first (below).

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
.venv/bin/python scripts/get_datasets.py --more  # optional: about 14 GB more, into ../external/more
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

With `--more`, add `--train ../external/genvideo --train ../external/more/genvideo`. Training
caches about 1.8 MB of frames per video, so 34,000 videos need about 62 GB of free disk on top of
the videos. `scripts/benchmark.py` tests it, or any other detector, on a fixed list of linked videos: see
[benchmark/README.md](benchmark/README.md).

## Run

```bash
set -a; source .env; set +a
make api                     # the whole site: http://127.0.0.1:8000
```

Or in a container, published on 127.0.0.1 only:

```bash
make build && make up        # http://127.0.0.1:8000
make down
```

To put it on the internet, point a domain name at the server, set `SITE_ADDRESS` to it and a long
`TRUTHLENS_ADMIN_KEY` in `.env`, then run `docker compose --profile https up -d`. Caddy gets the
certificate and passes each visitor's address on, so rate limits are per visitor.

The trained model lives in `models/`, which git ignores and the image does not contain. Copy that
folder to the server alongside the code (compose mounts it), and keep a backup: it is the one thing
that cannot be rebuilt quickly.

The server reads `.env` once, when it starts, from the folder it is started in.

## Using it

No login is needed to check a video. The Admin page (batch scoring, model versions, freeze) always
needs `TRUTHLENS_ADMIN_KEY` (32 characters or more); without one set, it stays closed. To require a
key for everything, set `TRUTHLENS_AUTH_DISABLED=false` and `TRUTHLENS_USER_KEY`.

**Check a video or image:** up to five files (MP4, MOV, WEBM, JPG, PNG, WEBP), or a link to a video file or to a YouTube, Vimeo, TikTok,
Instagram, X, Facebook or Reddit page. You get a verdict, the frames that mattered, a downloadable
report, what the file says about itself (Content Credentials), and a place to say whether the answer
was right. **Accuracy:** confusion matrices and other measurements for each test set.

Downloading from video and social sites may break their terms of service. Set
`TRUTHLENS_SITE_LINKS=false` to accept only direct file links.

## Results

Live model v0001, trained on 8,820 videos. "AI" here means a score of 50% or more.

| Test set | Videos (real / AI) | Accuracy | AI caught | Real wrongly flagged | ROC-AUC |
|---|---|---|---|---|---|
| Validation (held back from training data) | 480 / 500 | 93.4% | 92.2% | 5.4% | 0.985 |
| New videos, same generators | 1000 / 1000 | 78.8% | 71.2% | 13.7% | 0.883 |
| Generators not seen in training | 1000 / 1000 | 77.4% | 68.4% | 13.7% | 0.874 |
| Newest generators | 1000 / 150 | 80.5% | 42.0% | 13.7% | 0.733 |
| Another collection (DeepAction) | 100 / 600 | 40.1% | 37.3% | 43.0% | 0.432 |

**Do not rely on this model for videos from other sources.** On DeepAction it ranks videos
worse than a coin toss. On the newest generators it misses more than half of the AI clips
(the accuracy there looks high only because most of that set is real).

The validation score overstates real-world accuracy: CogVideoX clips are caught 91% of the
time in validation but 52% in the separate test set. The two "generators" rows reuse the real
videos of the "new videos" row. Confusion matrices are on the Results page and in `reports/`.

### AI videos fetched by link

1,036 videos from generators never used in training:

| Source | Videos | Called AI | Uncertain | Called real |
|---|---|---|---|---|
| CogVideoX | 200 | 35% | 12% | 52% |
| Distilled text-to-video models | 200 | 42% | 12% | 46% |
| Step-Video | 128 | 31% | 13% | 55% |
| Wan 2.1 14B | 200 | 22% | 10% | 68% |
| Kling | 200 | 14% | 8% | 79% |
| MiniMax | 108 | 8% | 12% | 80% |
| **All** | **1,036** | **26%** | **11%** | **63%** |

Real camera footage fetched by link has not been tested: the source limited requests after three
videos.

### What has been tried since

On 6,000 training videos, training on more generators raised the average AUC on the three
development sets by 0.07 (but flagged more real videos), and keeping finer picture detail did
not pass. A full run on 33,701 videos was stopped before its last stage and has not been
evaluated, so v0001 is still the live model.

## Model and data

TraceNet is our own network, trained from random weights; see
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Built with Python, PyTorch, OpenCV, ffmpeg,
scikit-learn and FastAPI; the pages are plain HTML, CSS and JavaScript. AI coding assistants (Claude Code, Antigravity) were
used to write and review code and documents.

| Data | Use | Licence as published |
|---|---|---|
| [GenBuster-200K-mini](https://huggingface.co/datasets/l8cv/GenBuster-200K-mini) | training | MIT |
| [GenBuster-Bench](https://huggingface.co/datasets/l8cv/GenBuster-Bench) | testing | MIT |
| [DeepAction](https://huggingface.co/datasets/faridlab/deepaction_v1) | testing | AI clips CC BY 4.0, real clips Pexels licence |

The GenBuster cards give a licence and nothing else, so the rights to their real footage are
not documented. Check this before any commercial use.

## Limitations

* Only short samples are examined: at most three 2 second windows of a video up to 30 seconds,
  and ten spread from start to end of a longer one (no length limit; files up to 2 GB). The score is
  their average, so a short AI part inside a long real video can be missed.
* Training covers a few generators; accuracy on others is far lower (see Results).
* Images are scored by a model trained on video, and have not been tested on camera photos.
* A verdict is an estimate, not proof.

## Troubleshooting

| What you see | Cause and fix |
|---|---|
| "A valid API key is required." | The key does not match what the running API loaded. Copy it again from `.env`, then restart the API (it reads `.env` only at start-up, and an exported `TRUTHLENS_USER_KEY` overrides the file). |
| "Could not reach the server." | The server is not running. Start it with `make api`. |
| "No trained model is available yet." | Nothing has been trained. See "Train the model". |
| Changes to code do not show | Stop the server and run `make api` again. |

## Development

```bash
make lint type test cov      # ruff, mypy --strict, pytest (synthetic videos only), coverage
make verify                  # every verification gate, see docs/VERIFICATION.md
```

Work happens on `main`; milestones are tags (`after-0b`, `after-p0-core`, `after-p1-p2`,
`after-verify-harness`). Design and process docs are in `docs/`.

Never commit videos or `.env` (both are in `.gitignore`).
