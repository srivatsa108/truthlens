# TruthLens: our own CNN + RNN video model (no pretrained weights)

Status: draft, awaiting approval. Nothing described here is built yet.

## Intent
Train a CNN + RNN video classifier (real or AI generated) entirely from our own training runs,
using the supplied videos plus public videos from Hugging Face and Kaggle. Understand the flow
of the tool, and judge the model with confusion matrices.

## Goals
- Every weight in the new model starts random and is trained by us.
- Videos from Hugging Face and Kaggle can be downloaded and used for training.
- The app scores uploads with the new model and shows its confusion matrices.

## Non-goals
- Pretrained backbones of any kind, including for features, crops or initialisation.
- Audio, face-swap detection, hosting changes.

## Anti-goals
- A high score that comes from dataset format (resolution, codec, length) rather than content.
- Test videos or their sources leaking into training.

## Constraints
- Apple M3, 16 GB. The repo and any packaged ZIP never contain videos.
- Fixed test sources stay as they are (`TEST_SOURCES`, 80 supplied videos).
- File names, paths and metadata are never model inputs.
- The supplied videos were not found under the home folder (searched 5 levels deep).

## Approaches
| Approach | Trade-off |
|---|---|
| A. Pretrained CNN unchanged, our GRU | Least data needed; uses pretrained weights |
| B. Pretrained CNN partly retrained, GRU | Likely stronger; uses pretrained weights; needs a GPU |
| C. CNN and GRU from scratch | Fully our own; needs much more data; likely weakest |

**Picked: C**, because we do not want any pretrained model. Known risk: the earlier from-scratch
CNN scored 0.803 rotation AUC against 0.976 for the shipped pretrained model (v0004).

## Flow
```
Hugging Face / Kaggle / supplied videos
  -> download, check, normalise (same size, frame rate and bitrate for both classes)
  -> split by source (test sources never seen)
  -> 16 evenly spaced frames per video
  -> stage 1: train CNN on single frames
  -> stage 2: train GRU on the CNN's per-frame outputs
  -> stage 3: fine-tune CNN + GRU together
  -> calibrate, evaluate, confusion matrices
  -> register model -> app: upload -> frames -> CNN -> GRU -> verdict + heatmaps
```

## Design
**Data.** `scripts/fetch_data.py` downloads from Hugging Face or Kaggle into `../external/real`
and `../external/ai`, and writes a manifest (dataset name, licence, source, file count).
It refuses a dataset with no recorded licence. Kaggle needs the user's own API token.

- Start with a subset of [GenVidBench](https://github.com/genvidbench/GenVidBench) (Hugging
  Face), about 5,000 real and 5,000 AI clips, balanced across generators. Check the licence on
  the dataset card first: the repo page shows conflicting licences.
- Kaggle: the downloader takes any dataset id. No suitable Kaggle set is chosen yet. The known
  deepfake sets (for example DFDC) are face swaps, a different task, so they are not mixed in.

**Model.** The existing `FrameCNN` (`src/truthlens/cnn/model.py`) without its final layer,
followed by a 1-layer GRU and one output. Input: 16 frames. Augmentation: crop, flip,
brightness, re-compression, blur.

**Training.** `scripts/train_cnn_rnn.py`, in the three stages above, with early stopping on a
validation set split by source. Saves a checkpoint each epoch so it can resume. If one full
run takes longer than overnight on the Mac, the same script runs on a Kaggle GPU notebook.

**Evaluation.** Reported for the held-out 80 videos, the 4-fold source rotation, and a set of
external sources not used in training:
- confusion matrix Real/AI at 0.5 (2x2);
- confusion matrix Real/Uncertain/AI using the verdict thresholds (2x3);
- precision, recall, F1, AUC.

Two training rounds are compared: supplied data only, and supplied plus external. External
data is kept only if it improves the held-out result.

**App.** A new model kind `cnn_rnn` in the model registry (weights hash-checked, loaded with
`weights_only=True`), a detection service for it, and the matrices on the Results page.
Explanation text that names EfficientNet is updated.

## Calls made here (change any of them)
- The new model becomes the active one even if it scores below v0004, since v0004 is
  pretrained. v0004 stays in the registry for comparison and rollback.
- Training is run by script, as the current CNN models are, not from a UI button.

## Open
- Where the supplied videos are. Without them there is no held-out 80 and no comparison with
  earlier results.

## Left to the builder
GRU size, learning rates, epochs, exact clip counts per generator, chart styling.
