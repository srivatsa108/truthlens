# TruthLens architecture

TruthLens takes a short video and estimates whether it is AI-generated. The model,
**TraceNet**, is designed for this project and trained from random weights. No pretrained
network is used anywhere.

## 1. The running system

```
Browser
  |
  v
Streamlit UI (ui/app.py, ui/views/)          holds no model, reads no files
  |  HTTP, only through ui/api_client.py
  v
FastAPI (api/main.py, api/routes.py)         limits, checks, routing
  |
  +-- upload: validate -> temp file -> Deps.service() -> report -> delete file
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
1. `ui/views/detect.py` sends the file to `POST /v1/analyze`.
2. `api/routes.py` checks size, name and file signature, then writes a temporary file.
3. `bootstrap.Deps.service()` loads the current model, checking its SHA-256.
4. The worker re-encodes the clip exactly as in training and returns 8 frames.
5. `cnnrnn/serve.py` scores the centre crop, four corners and the mirror image, and draws
   the heatmaps.
6. Real below 0.35, AI above 0.65, otherwise Uncertain.
7. The report goes back to the screen and the temporary file is deleted.

A pasted link goes to `POST /v1/analyze-url`: `ingest/fetch_url.py` downloads the file
(public addresses only, size and time capped), then steps 3 to 7 are the same.

## 2. TraceNet (`src/truthlens/cnnrnn/model.py`)

```
8 frames, 128x128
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
scripts/get_datasets.py    GenBuster-200K-mini, GenBuster-Bench, DeepAction -> ../external/
cnnrnn/data.py             re-encode: first 2 s, 320x320, 25 fps -> 8 frames, cached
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
| Only the first 2 seconds, 8 frames | Every clip is at least that long, so length cannot give the answer away | Anything later is never seen |
| Re-encode training and uploads the same way | Format cannot be a shortcut, and the app sees what the model learned | Some fine detail is lost; ffmpeg runs for every upload |
| Random blur and re-compression in training | Real uploads have been re-encoded | A harder task |
| Test on unseen generators and another collection | Scores on familiar data flatter a detector | The honest numbers are lower |
| Three training stages | A GRU over an untrained CNN has nothing to read | Three settings instead of one |
| No login | The app is meant to be public | Every visitor can use every page, including training and model changes. `TRUTHLENS_AUTH_DISABLED=false` restores keys |
| Decode in a separate process | A broken or hostile video cannot take down the API | Some start-up time per video |
| UI talks only to the API | One place for checks and limits | Data passes as JSON over HTTP |

## 5. Before putting it on the public internet
- Publish only the UI, behind HTTPS. `docker-compose.yml` currently binds to 127.0.0.1.
- All visitors reach the API from the UI's one address, so they share its rate limit
  (30 analyses a minute).
- With no login, anyone can replace the model. Freeze it, or turn keys back on.
- The Docker image has not been rebuilt since PyTorch was added to it.
