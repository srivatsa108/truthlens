# From-scratch CNN + RNN Implementation Plan

**Goal:** Train our own video classifier with no pretrained weights and report confusion matrices.

**Spec:** `docs/superpowers/specs/2026-12-28-from-scratch-cnn-rnn-design.md`

**Global constraints:** no pretrained weights; `TEST_SOURCES` never trained or tuned on; file
names and metadata are never model inputs; videos stay out of the repo; checkpoints load with
`weights_only=True`.

**Review focus:** unreadable or very short video (skip and report); only one source for a class
(stop with a message); interrupted training (resume); hostile archive paths (rejected by
extraction); dataset with no licence (refused).

- [x] Task 1: `cnnrnn/model.py`, `cnnrnn/data.py` (normalise, cache, source split)
- [x] Task 2: `cnnrnn/train.py` (three stages, early stopping, resume)
- [x] Task 3: `cnnrnn/evaluate.py` (Platt, 2x2 and 2x3 matrices, precision, recall, F1, AUC)
- [x] Task 4: `scripts/train_cnn_rnn.py`, `scripts/fetch_data.py`, tests in `tests/test_cnnrnn.py`
- [x] Task 5: registry kind `cnn_rnn`, detection service, Grad-CAM, Results page
- [x] Task 6: remove the pretrained backbone code once Task 5 works

## Changes made during execution
- Model is TraceNet (picture and residual encoders, motion input, attention) instead of
  plain CNN + GRU: the owner asked for an original model.
- Data is GenBuster-200K-mini for training; GenBuster-Bench and DeepAction for testing.
  The fixed supplied-source test split is replaced, because those videos are not on this
  machine (they can be added with `--supplied`).
- 8 frames from the first 2 seconds instead of 16 from 10 seconds.
- Nothing is committed: the owner has not asked for commits.
