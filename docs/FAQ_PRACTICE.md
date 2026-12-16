# Practice questions for the judges

Answers cite the generated reports. Fill the `[[...]]` from them; `make docs-check` flags any left.

1. **Why this model?** The grouped-CV comparison in `MODEL_SELECTION.md`: [[winner, numbers]]. Ties within one fold standard deviation go to the more explainable model.
2. **Why not a CNN or video transformer?** 312 videos is too few, the brief limits us to the supplied data, it needs a GPU, and it is hard to explain.
3. **How do you know there is no leakage?** Grouped CV with a split-integrity test, a shuffled-label control near 0.5 ([[value]]), and content-only features.
4. **What if metadata separates the classes?** We measured it ([[METADATA-ONLY AUC]]), excluded it from the primary model and report it only as a baseline and ablation.
5. **Why is the AUC not higher?** Small data and mixed sources; the interval is [[CI]]; a modest honest number beats a leaky 0.99.
6. **What does the confidence interval mean?** A group-aware bootstrap of the out-of-fold predictions; the true performance on new sources of the same kind is likely inside it.
7. **What happens on a new generator?** Likely worse; the novelty score warns when a video is unlike the training data.
8. **How do you handle false positives?** The uncertain band, the counter-evidence panel and the wording "estimate, not proof". [[false-positive rate at the chosen threshold]]
9. **Why is the verdict sometimes "uncertain"?** Because evidence is mixed. [[share uncertain]] of out-of-fold videos land there.
10. **Are the explanations honest?** The deletion test: removing the top SHAP features hurts confidence more than random removal ([[numbers]]).
11. **Is the probability calibrated?** Platt scaling on out-of-fold predictions; Brier [[value]]; the report quotes the observed rate near each score.
12. **What does re-encoding do?** [[robustness table]]. An attacker can lower the score; we state it.
13. **How is the app secured?** Two roles, constant-time keys, upload caps, no shell, decoder sandbox, hashed model, read-only non-root containers, no URL fetching. See `THREAT_MODEL.md`.
14. **Can the model change on test day?** No: `MODEL_FROZEN` blocks training; unfreezing needs the admin key and a typed phrase and is logged.
15. **How do you know `predictions.csv` is valid?** The built-in validator checks header, names (case and spaces preserved), duplicates, row count and range before the download button appears.
16. **What if one test video is corrupt?** The batch continues, flags it, writes the neutral value 0.5 and lists it in the report.
17. **Why these features?** Each has a written hypothesis in `FEATURE_HYPOTHESES.md` with evidence: [[best family and its ablation drop]].
18. **What did you not do?** No pretrained detectors, no external data, no audio analysis, no hardened gateway profile.
19. **How reproducible is it?** Seeds come from the config; two runs on the same data give the same manifest apart from the timestamp; dependencies are hash-pinned.
20. **What would you do next?** More sources per class, audio and lip-sync cues, a cross-generator evaluation set.
