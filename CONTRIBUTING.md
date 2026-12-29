# Contributing to TruthLens

## Set up
```bash
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"   # needs ffmpeg on the PATH
.venv/bin/python -m pytest -q
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy src
```

## Most useful contributions
1. Videos the model gets wrong, as public links with the true answer and how you know it.
2. Real camera footage and new generators for testing.
3. Results from another detector on the [benchmark](benchmark/README.md).
4. Training experiments that raise accuracy on unfamiliar sources. See `docs/PLAN.md`.

## Rules
* No pretrained models.
* Never tune on a frozen test set. Choose with development sets only.
* Report every test set, including the ones that got worse.
* Do not commit videos, model files or keys.
* Only share videos you are allowed to share, and nothing that shows a private person
  without their consent.

Contributions are accepted under the Apache-2.0 licence.
