# TruthLens architecture

TruthLens takes a short video and estimates whether it is AI-generated. The model,
**TraceNet**, is designed for this project and trained from random weights. No pretrained
network is used anywhere.

## 1. The running system

```
Browser  (web/index.html, app.js, app.css: no framework, no build step)
  |  HTTPS, same origin
  v
FastAPI (api/main.py, api/routes.py)         serves the pages; limits, checks, routing
  |
  +-- upload or link: validate -> temp file -> Deps.service() -> report -> delete file
  |                                        |
  |                                        v
  |                         worker.py in a separate process (ingest/backend.py)
  |                         decodes the video under time and resource limits
  |
  +-- long work: jobs/runner.py queue -> jobs/handlers.py   (audit, train, batch)
  |                  state in work/jobs.sqlite
  |
  +-- models: modeling/store.py registry, versioned, SHA-256 checked before load
```

`bootstrap.py` is the only place these parts are wired together.

### One upload, step by step
1. `web/app.js` sends the file to `POST /v1/analyze`.
2. `api/routes.py` checks size, name and file signature, then writes a temporary file.
3. `bootstrap.Deps.service()` loads the current model, checking its SHA-256.
4. The worker re-encodes 2 second windows and returns 8 frames each: up to three for a video of
   30 s or less, ten spread over a longer one. It seeks to each, so length hardly changes the cost.
5. `cnnrnn/serve.py` averages the windows, scores other crops and the mirror image for the range,
   and draws the heatmaps.
6. Real below 0.35, AI above 0.65, otherwise Uncertain.
7. The report goes back to the screen and the temporary file is deleted.

A pasted link goes to `POST /v1/analyze-url`. A direct file is fetched by `ingest/fetch_url.py`
(public addresses only, size and time capped); a page on a listed video or social site is fetched by
`ingest/social.py` (yt-dlp in a child process). Then steps 3 to 7 are the same.
`ingest/provenance.py` reads Content Credentials and file tags and reports them beside the verdict.

## 2. TraceNet (`src/truthlens/cnnrnn/model.py`)

```
8 frames, 160x160
   |-- picture ------------------> CNN encoder (4 blocks) --> 192 numbers --|
   |-- noise residual -----------> CNN encoder (4 blocks) --> 128 numbers --|
                                                                            v
            per frame: features, and the change since the previous frame --> GRU (96)
                                                                            v
                                     attention: which moments matter --> one score
```

The **noise residual** is each pixel minus the mean of its neighbourhood. Flat colour and
shapes vanish and fine grain remains, which is where video generators tend to differ from
cameras. Convolutions, GRUs and attention are standard building blocks; how they are put
together here is this project's own design. It is not claimed as a research result.

## 3. Training

```
scripts/get_datasets.py    GenBuster-200K-mini, GenVideo, GenBuster-Bench, DeepAction -> ../external/
cnnrnn/data.py             re-encode: 320x320, 8 fps -> 8 frames from 2 s, cached
                           hold back 10% of every source for validation
cnnrnn/train.py  stage 1   encoders learn from single frames
                 stage 2   GRU and attention learn, encoders held still
                 stage 3   everything fine-tunes together
cnnrnn/evaluate.py         calibration, confusion matrices, precision, recall, F1, AUC
scripts/train_cnn_rnn.py   saves reports/tracenet.json and registers the model in models/
```

| Test set | What it answers |
|---|---|
| GenBuster-Bench `id` | New videos from generators seen in training |
| GenBuster-Bench `ood` | Generators never seen in training |
| GenBuster-Bench `wild` | The newest generators |
| DeepAction | A different collection, with different real footage |

## 4. Decisions

| Decision | Why | What it costs |
|---|---|---|
| Our own network, no pretrained weights | Owner's choice | Needs more data; a large pretrained network would likely score higher |
| A second branch on the noise residual | Gives the model the fine detail directly | A little more to train |
| GRU on features and their change | Generated video often differs in how it moves and flickers | More to train than a frame-only model |
| Attention over frames | Some moments are more telling than others | One more thing that can overfit |
| Short windows of 8 frames at about 4 per second | Every clip has at least that much, so length cannot give the answer away | Most of a long video is never seen |
| Re-encode training and uploads the same way | Format cannot be a shortcut, and the app sees what the model learned | Some fine detail is lost; ffmpeg runs for every upload |
| Random blur, re-compression and speed changes in training | Real uploads have been re-encoded, and generators differ in frame rate and motion | A harder task |
| Test on unseen generators and another collection | Scores on familiar data flatter a detector | The honest numbers are lower |
| Three training stages | A GRU over an untrained CNN has nothing to read | Three settings instead of one |
| No login to check a video; a key for Admin | The site is public, but replacing the model is not for visitors | The admin must keep a key |
| Decode in a separate process | A broken or hostile video cannot take down the server | Some start-up time per video |
| Plain pages served by FastAPI, not Streamlit | One program to run and protect, real visitor addresses for rate limits, full control of light and dark | The pages are code we maintain ourselves |
| The server may reach the internet | Needed to fetch links | A hostile link is a risk, limited by the address checks and the site list |

## 5. Before putting it on the public internet
- Use the `https` profile and publish nothing else.
- Set `TRUTHLENS_ADMIN_KEY`, and freeze the model.
- Feedback and consented videos collect in `work/feedback/`; tell visitors what you keep and for how long.
- At most two analyses run at once. More traffic needs more servers or a queue.
