# Extending TruthLens

Everything below is one new class plus one registry line. No pipeline edits.

## A new feature extractor
```python
# src/truthlens/features/edges.py
from truthlens.domain.models import SampledVideo
from truthlens.features.base import BaseExtractor, gray

class EdgeExtractor(BaseExtractor):
    name = "edges"; version = "1"
    description = "Mean gradient magnitude."
    direction_hint = "Generated frames can be softer."
    def extract(self, video: SampledVideo) -> dict[str, float]:
        import cv2, numpy as np
        return {"grad_mean": float(np.mean([np.abs(cv2.Sobel(gray(f), cv2.CV_32F, 1, 0)).mean()
                                            for f in video.spatial]))}
```
1. Register it: add the class to the tuple in `features/registry.py`.
2. Enable it: add `"edges"` to `[features] enabled` in `config/truthlens.toml`.
3. Add a sentence for each feature in `explain/evidence_text.py` (`FEATURE_TEXT`).
4. Add a known-answer test (see `tests/test_features.py`: noise rises, blur lowers sharpness).
5. Add a hypothesis row to `docs/FEATURE_HYPOTHESES.md` before looking at results.
Only this family is recomputed: the cache key holds the extractor name, version and parameters.
Bump `version` whenever the maths changes.

## A new model candidate
Add a branch to `make_model`, `default_params` and `sample_params` in `modeling/trainer.py`, add
the name to the `Literal` in `config.ModelCfg.candidates`, and add it to `PREFERENCE`. The same
grouped CV and tie-break rules apply. The effort budget allows no new model families without a
written reason.

## A new verification gate
Add a check to `services/verify.py` (`add("name", ok, detail)`). Promote refuses if any check fails.

## Change a tunable
Edit `config/truthlens.toml`, or set `TRUTHLENS__SECTION__KEY=value`. Unknown keys are rejected at
start-up; the Models page shows the effective config and its hash.

## Retrain after a data or feature change
Train page: Extract, then Train. A new model version is created; the old one is never overwritten.
Use the Models page to Promote (runs quick-verify) or Rollback. Set `TRUTHLENS_MODEL_FROZEN=true`
once the final model is chosen; unfreezing needs the admin key and the typed phrase.
