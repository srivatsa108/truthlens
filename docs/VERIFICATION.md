# Verification gates

`make verify-fast` runs G1, G2, G3, G5. `make verify` runs every gate that does not need real
results (G1 to G5, G8, G10 to G12). Add `WITH_DOCS=1` once the real training data has produced the
reports (G15). Thresholds live in `config/verify.toml`. Results go to `reports/latest.md`.
A gate whose tool is not installed is reported as SKIP, meaning "not verified". It is never a pass.

| Gate | What it checks | Pass condition | Why |
|---|---|---|---|
| G1 | ruff, ruff format, mypy --strict | zero errors | consistent, typed code |
| G2 | full test suite and coverage | all pass, coverage 80% or more on `truthlens` | regressions and untested paths |
| G3 | bandit, pip-audit (gitleaks and semgrep if installed) | no medium or high findings, no known vulnerable dependency | OWASP A06 and A08 |
| G4 | compose assertions (docker CLI; trivy if installed) | non-root, read-only, all capabilities dropped, no-new-privileges, limits, only the UI publishes a port on 127.0.0.1, internal network | OWASP A05 |
| G5 | `tests/test_api_security.py` | all pass | auth, roles, upload hardening, headers, config |
| G8 | malformed-upload flood, auth abuse, decode timeout | 4xx only, no leftover temp files, valid users still served | availability |
| G10 | two trainings with one seed | identical manifests and predictions | reproducibility |
| G11 | `scripts/package.py` dry run | no videos, `.env` or secret-like text in the ZIP | privacy |
| G12 | known-answer and metamorphic tests, split and calibration logic, SHAP additivity | all pass | the logic is right, not just present |
| G15 | `scripts/docs_check.py` | every generated section exists, no placeholders | docs match the data |

## Gates from the design that are handled differently
- **G6 (schemathesis):** the OpenAPI document is switched off on purpose (`openapi_url=None`), so a fuzzer
  has no schema to read. The same ground is covered by the strict request schemas and the malformed-input tests.
- **G7 (compose end to end):** the full flow (audit, extract, train, evaluate, detect, batch, CSV download)
  runs against the real API and job runner in `tests/test_e2e.py`. Running it against the containers needs the
  Docker daemon.
- **G9 (accuracy and honesty on the real data):** these are produced by the evaluate and train jobs and written to
  `docs/EVALUATION.md`: split integrity (a test), metadata-only score, sanity floor, nested AUC with intervals,
  fold spread, calibration, uncertain share, robustness and faithfulness. Thresholds for the warnings
  (fold std, calibration error, uncertain share) are in `config/verify.toml`.
- **G13 (own AI videos):** not wired in. Those videos must never train, tune or be reported (design E1).
- **G14 (performance baselines):** the 40-video rehearsal measured about 26 s on the real sample format
  (10 s, 720x1280) on a laptop; a saved baseline for regression comparison is not stored yet.
- **Soak, Slowloris and 20-user load tests (D3):** not run. They need a long-running stack and `locust`.

## Rules for fixing a failure
Fix the cause, not the check. Do not loosen a threshold, skip a test or add an ignore to make a gate pass; if a
threshold looks wrong, record the evidence and decide as a team. A data-dependent failure goes into
`docs/EVALUATION.md` as a finding.
