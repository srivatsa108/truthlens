# Threat model (STRIDE)

Assets: the private videos, the trained model, the API keys, the integrity of `predictions.csv`.
Trust boundary: the browser and every uploaded file are untrusted. The API and decoder subprocess
are trusted code that handles untrusted data.

| STRIDE | Threat | Control | Test |
|---|---|---|---|
| Spoofing | Acting as admin, guessing a key | Admin always needs its key. Two long random keys from the environment (at least 32 characters, enforced at start-up, the two must differ), constant-time compare, failed attempts throttled after 10 per minute per client, no default credentials | `test_api_security.py` (401, lockout) |
| Tampering | Edited model file, edited manifest | SHA-256 of model, extras and manifest checked on every load; skops format; `current` pointer holds the manifest hash | `test_modeling.py`, `test_e2e.py::test_07` |
| Tampering | Hostile file name reaching a path or command | Names are data: length and separator checks, never joined to a path, argv lists only, server decides folders | `test_hostile_names_are_rejected`, folder tests |
| Repudiation | No record of promote, rollback, freeze | Append-only audit log in the model folder; JSON request logs with request id | `test_registry_never_overwrites_and_rolls_back` |
| Information disclosure | Videos or keys leaking via logs, errors, reports | No file names, keys or content in logs; generic error bodies; reports contain thumbnails and numbers only; no route serves files | error and report tests |
| Information disclosure | Videos leaving the machine | Inference is local; only consented feedback videos are kept | `test_social_provenance_feedback.py` |
| Spoofing | Server made to fetch internal addresses through a link (SSRF) | Direct links: public addresses only, checked on every hop. Site links: https and a fixed list of sites | `test_social_provenance_feedback.py`, URL tests |
| Tampering | Script injected through file names, tags or report text | Pages build text nodes only; content policy allows only the site's own files | `test_web.py` |
| Denial of service | Huge, long or malformed video; request floods | Size, duration, resolution and frame caps; ffprobe and decode timeouts; rlimited subprocess; rate limits; one job at a time; queue limit | caps and queue tests |
| Elevation of privilege | USER key starting jobs or training | Role decided by key on every route; admin routes deny by default | `test_user_key_gets_403...` |
| Elevation of privilege | Malicious media exploiting the decoder | Decoding only in a child process with CPU and memory limits, non-root read-only container, all capabilities dropped | design; compose config |

Residual risks, stated plainly:
- ffmpeg and OpenCV parse untrusted media. The sandbox limits damage but is not a guarantee;
  keep the base image and libraries updated (`make audit`, Dependabot).
- Memory limits on the decoder are enforced on Linux (containers); macOS does not enforce `RLIMIT_AS`.
- A file name that starts with `=`, `+`, `-` or `@` is written to the CSV exactly as supplied, as the brief
  requires; open the CSV as plain text rather than in a spreadsheet.
- Valid keys are still served while failed attempts from the same address are throttled. Many people can share one network address, so locking out every request from it would let one mistyped key block all of them. Keys are 256-bit random strings, so online guessing is not feasible either way.
- A determined attacker can re-encode or edit a fake to lower its score. See the Results section of the README.
