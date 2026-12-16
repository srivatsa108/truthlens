# Five-minute presentation (script and timing)

Every number must come from `docs/EVALUATION.md`, `docs/MODEL_SELECTION.md` or `docs/MODEL_CARD.md`.
Replace each `[[...]]` after training; `make docs-check` fails while any remain.

| Time | Slide | Say | Evidence on screen |
|---|---|---|---|
| 0:00 | Problem | Fake endorsements and impersonation scams; a false accusation and a missed fake both cost something; so the tool gives a probability, a band and the reasons. | `PROBLEM_UNDERSTANDING.md` |
| 0:30 | Data findings | [[N real / N AI videos, N quarantined, N groups]]. A metadata-only model scored [[METADATA-ONLY AUC]], which is [[a shortcut / not a shortcut]], so the main model uses content only. | Dataset page |
| 1:15 | The split | Random splits leak the same source into train and test; we used grouped, stratified, repeated CV with nested search. | `EVALUATION.md` section 3 |
| 1:45 | Models | Four candidates on identical folds: [[AUC +- std for each]]. We chose [[MODEL]] because [[reason from MODEL_SELECTION.md]]. | comparison table |
| 2:15 | Live demo | Upload one video; read the verdict, the band, two pieces of evidence for and one against, the reliability line. | Detect page |
| 3:15 | Is it real? | Nested AUC [[AUC and 95% CI]]; permutation p = [[P-VALUE]]; ablation shows [[family]] matters most; the deletion test shows the explanations are faithful ([[top vs random drop]]). | rigor and faithfulness tables |
| 3:50 | Failure and robustness | One failure case and why; after re-encoding the AUC falls to [[ROBUSTNESS AUC]]. We state this rather than hide it. | `FAILURE_GALLERY.md` (synthetic stand-ins on slides) |
| 4:20 | Security and architecture | Offline, two containers, role keys, no shell, decoder in a limited subprocess, SHA-256 verified model. | `THREAT_MODEL.md` |
| 4:45 | Limits and next steps | Small data, new generators, compression; a human decides. Next: more sources, audio cues. | model card |

Timing check: read it aloud once and confirm it ends at or before 5:00.
Never show a private frame on a slide. Use the synthetic clips from `tests/synth.py` for demos
if the instructor asks for a public example.
