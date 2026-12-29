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
* Frozen (looked at once, for the winner): the AI link sets in `scripts/link_test.py`.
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

## Then
1. Train the kept ideas together on all data.
2. Run the frozen test once. Replace v0001 only if it catches more AI without wrongly
   flagging more real video.
3. Scale the data (GenVideo shards: download, convert, delete) and revisit motion.
