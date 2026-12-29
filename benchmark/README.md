# An honest test for AI-video detectors

Most detectors quote accuracy on videos like the ones they were trained on. This test uses a
fixed list of links ([links.csv](links.csv)) and always reports false alarms on real footage
next to what was caught.

| Side | Videos | Sources |
|---|---|---|
| AI | 1,036 | CogVideoX, distilled text-to-video, Kling, MiniMax, Step-Video, Wan 2.1 |
| Real | 1,200 | Charades (home recordings), ActivityNet (web video) |

## Run it

```bash
python scripts/benchmark.py run                                        # TruthLens
python scripts/benchmark.py run --name mine --command "python mine.py {video}"
python scripts/benchmark.py summary --name mine
```

Your program gets the path of one video and prints, as its last line, the probability from 0 to
1 that the video is AI-made. Above 0.65 counts as "likely AI", below 0.35 as "likely real".
Each video is deleted after it is scored. A stopped run carries on where it left off.
`--limit 100` gives a quick try-out; its numbers are not a result.

## Add your detector to the scoreboard

Open a pull request with the table the script printed, a link to the detector, and what it was
trained on. A detector trained on any of the sources above must say so.

## What this test cannot tell you

* The real videos are older and often smaller than the AI ones. A detector can score well by
  telling size or compression apart, so a good result is not proof that it spots AI.
* Real footage from new phones and heavily edited real videos are not covered.
* The list is public, so anyone can tune to it. Treat a surprising score with care.
* The videos belong to their authors and stay under each dataset's own terms. This repository
  holds links only.
