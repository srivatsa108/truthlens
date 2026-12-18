# Verification report

Run: 20261217_120804

| Gate | Name | Status | Detail |
|---|---|---|---|
| G1 | Style and types | PASS | zero errors |
| G2 | Tests and coverage | PASS | ? passed, coverage 91.4% (floor 80%) |
| G3 | Security static checks | PASS | bandit ok; pip-audit ok; gitleaks NOT RUN (not installed); semgrep NOT RUN (not installed) |
| G4 | Container and compose assertions | PASS | compose assertions hold; trivy NOT RUN (not installed) |
| G5 | Security tests | PASS | 26 passed |
| G8 | Stress and abuse | PASS | 3 passed |
| G10 | Reproducibility | PASS | 2 passed |
| G11 | Packaging dry run | PASS | Wrote /Users/srivatsask/Desktop/Hackathon - truLens/VerifyDryRun.zip (118 files, no videos, .env or secrets fo |
| G12 | Logic correctness (known-answer, metamorphic) | PASS | 30 passed |
