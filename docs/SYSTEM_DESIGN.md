# System design (as built)

The full design and its rationale are in `docs/design/PART_A_DESIGN.md`. This file lists
what was built and where it differs from that design.

```mermaid
flowchart LR
    U[Browser] -->|127.0.0.1:8501| UI[ui: Streamlit]
    UI -->|HTTP + X-API-Key, internal network| API[api: FastAPI]
    API --> SVC[DetectionService]
    API --> JOBS[JobRunner: one job at a time, SQLite state]
    SVC --> BE[SubprocessBackend: rlimited worker]
    JOBS --> BE
    BE --> FE[Preprocessor + WindowSampler + extractors + feature cache]
    SVC --> REG[(ModelRegistry: skops + SHA-256 + manifest)]
    SVC --> EXP[ShapExplainer + JustificationBuilder]
```

## Layers (one package, `truthlens`)
- `ingest/`: validator, ffprobe wrapper, sampler, preprocessor, `SubprocessBackend`.
- `features/`: plug-in extractors, registry, pipeline with a content-hash cache.
- `modeling/`: labels, audit, grouping, cross-validation, trainer, calibration, rigor,
  diagnostics, robustness, registry (`store.py`).
- `explain/`: SHAP wrapper, evidence text table, frame picker, Justification Report.
- `services/`: `DetectionService` (one scoring path for API and batch), promote quick-verify.
- `jobs/`: SQLite store, runner, handlers, CSV validator.
- `api/`: factory, security (roles, lockout), routes, schemas.
- `bootstrap.py`: the only place concrete classes are wired.

## Deviations from the design, and why
| Design | Built | Reason |
|---|---|---|
| Verdict thresholds written to `config/truthlens.toml` | Stored in each model's `manifest.json`; the config values are the fallback | Thresholds belong to the model version they were tuned for, and training must not rewrite a config file |
| Batch page can also take uploads | Folder mount only | Keeps one server-side path to files and no upload of 40 large videos |
| Feature checkboxes on the Train page | Families are set in the config file | Cache keys already make a change cheap; the UI toggle is a P2 convenience |
| Hardened profile (gateway, no-egress worker) | Not built | P3, deferred by the tier rules |
| Hash-pinned base image digests | Tag pinned; `make pin-digests` prints the digest | Needs network access to the registry |
| Job CPU work in a subprocess | Each video is decoded in a resource-limited subprocess; the job loop is a thread | The API stays responsive because decoding never runs in the API process |
| Docker images | Written and validated with `docker compose config`; not built here | The Docker daemon was not running while this was written |
