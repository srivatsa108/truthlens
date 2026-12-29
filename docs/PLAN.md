# Plan: make the model work on videos it has not seen

## Problem
63% of 1,036 AI videos from unfamiliar generators are called real (see MODEL_CARD.md).

## Suspected causes
1. **Fine detail is thrown away.** Each video is scaled to 320 px, re-encoded at CRF 28,
   then shrunk to 160 px. Generator traces live in that detail.
2. **Too few generators** in training.
3. **Motion is barely used.**

## Test sets
* Development (used to choose): DeepAction, GenBuster-Bench unseen and newest generators.
* Frozen (looked at once, for the winner): the AI link sets in `scripts/benchmark.py`.
  Their v0001 scores are the baseline above. Real videos: every other one of
  GenBuster-Bench `id`; development uses the rest.

## Experiments (same small training sample, same schedule, one change each)
| Arm | Change | Tests cause |
|---|---|---|
| base | none | - |
| native | crop at original resolution, CRF 18, no shrinking | 1 |
| wider | base plus ten GenVideo generators | 2 |

Rule: an idea is kept if mean development AUC rises by at least 0.03 and no development set
drops by more than 0.05.

## Results (6,000 training videos each, development AUC)
| Arm | DeepAction | Unseen generators | Newest generators | Kept? |
|---|---|---|---|---|
| base | 0.427 | 0.877 | 0.699 | - |
| native | 0.525 | 0.777 | 0.745 | No: one set drops 0.10 |
| wider | 0.588 | 0.856 | 0.765 | Yes: mean +0.07 |

`wider` also flags more real video (16% to 19% on two sets, 44% to 55% on DeepAction).

The full run (33,701 videos) finished the first two of three stages (validation AUC 0.942, same
sources as training) and was stopped. It has not been calibrated or tested.

## Then
1. Train the kept ideas together on all data.
2. Run the frozen test once. Replace v0001 only if it catches more AI without wrongly
   flagging more real video.
3. Scale the data (GenVideo shards: download, convert, delete) and revisit motion.
