# Problem understanding (draft)

## The threat
Synthetic video makes fake endorsements and impersonation scams cheap to produce. A short clip of a trusted person apparently promoting a product, an investment scheme or a "fundraiser" can reach many people before anyone checks it. Viewers rarely have a way to tell whether a clip is real.

## Who is harmed
- Viewers who act on the clip and lose money or trust.
- The person or brand impersonated, whose reputation is used without consent.
- Honest creators whose real videos get doubted ("liar's dividend").
- Platforms and moderators who must triage large volumes of clips.

## Cost of each error
- **False accusation (real video flagged as AI):** a real creator is wrongly called a fraud; a moderator may remove genuine content; trust in the tool erodes.
- **Missed fake (AI video passed as real):** a scam clip stays up and viewers are deceived.
Which error costs more depends on the use. Triage for moderators can tolerate more false alarms; a public accusation cannot.

## Why the verdict has an "uncertain" band
A single probability near the middle is not a decision. An explicit uncertain band tells the user that the evidence is mixed and a human should look, instead of forcing a confident label the model cannot support.

## What this tool is not
It is not proof. It gives a probability estimate from patterns learned on a small supplied dataset. New generators, re-uploads and heavy compression can change the signal. Every result shows the estimate, its uncertainty and this disclaimer.

## Decisions to finalise after training
- Verdict thresholds (low and high) and the share of videos left "uncertain".
- Which error to prefer (fewer false accusations or fewer missed fakes) and the threshold choice that follows.
- Whether any metadata feature is used (default: no; ablation only).
- Probability clip range for the submitted `predictions.csv`.
- Wording of the limitations once robustness and failure analysis are known.
