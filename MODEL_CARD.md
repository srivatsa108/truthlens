# Model card: TraceNet v0001

## What it is
A 1.07-million-parameter video classifier that estimates whether a clip is AI-generated.
It was trained from random weights: no pretrained network is used. It reads 8 frames from
each 2-second window through a picture encoder and a noise-residual encoder, then a GRU
with attention.

## Intended use
Research, learning, and a first hint about a video. **Not** evidence: do not use a verdict to
accuse, moderate, or publish a claim about a person or a clip.

## Training data
8,820 videos from GenBuster-200K-mini, listed as MIT by its publisher. Test sets come from
GenBuster-Bench, DeepAction v1 and GenVideo-50k. Real clips inside these collections come
from other sources with their own terms, which this project has not verified. Check them
before redistributing the data or using the weights commercially.

## How well it works
On sources like its training data it ranks well (AUC about 0.88 on new videos). It fails on
unfamiliar ones:

| AI videos fetched by link, never used in training | Videos | Called AI | Uncertain | Called real |
|---|---|---|---|---|
| CogVideoX | 200 | 35% | 12% | 52% |
| Distilled text-to-video models | 200 | 42% | 12% | 46% |
| Step-Video | 128 | 31% | 13% | 55% |
| Wan 2.1 14B | 200 | 22% | 10% | 68% |
| Kling | 200 | 14% | 8% | 79% |
| MiniMax | 108 | 8% | 12% | 80% |
| **All** | **1,036** | **26%** | **11%** | **63%** |

On a different collection (DeepAction) it ranks worse than guessing (AUC 0.43).

The live model is v0001. A larger run on 33,701 videos was stopped before it finished and is not
in use.

## Known limits
* Misses most AI video from generators it has not seen.
* Barely uses motion: one still frame scores almost as well as a clip.
* Only short windows are examined, so a brief AI part in a long video can be missed.
* Not tested on a large set of recent phone footage.
