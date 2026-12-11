# Web app

A small FastAPI server and a static page for the three classifiers of the project:

| `model` | Model | By | Output |
|---|---|---|---|
| `qwen3_lora` (default) | Qwen3-0.6B + LoRA | Yojun Moon | probabilities |
| `svm` | Linear SVM | Minsu Kim | margins |
| `charlm` | Character n-gram language model | Mose Kim | probabilities |

- **Classify**: choose a model, or compare all three side by side (one row per name, rows where
  the models disagree are highlighted). Paste names or load a `.txt` / `.csv` file (up to 20,000
  names), switch between the include and exclude policy, move the threshold, sort and filter the
  table, and download the results as CSV or JSON. Changing the policy or threshold does not call
  the server again. The chosen model and recent inputs are kept in the browser's local storage
  only.
- **Results**: for the chosen model, test-set metrics, confusion matrix, accuracy by kind of name,
  and a searchable list of every misclassified name. This page reads `static/results.json` and
  needs no model.
- **API**: `POST /api/classify`, `GET /api/classify?name=`, `GET /api/info`, `GET /api/health`,
  with interactive documentation at `/api/docs`. `model` selects the classifier; a request
  without it uses `qwen3_lora`, as before the other two were added.

The SVM gives margins, not probabilities. For `model: "svm"` the response has `p: null` and
`margins` (three numbers), `score` is 1 or 0 depending on whether the predicted class counts as
Korean under the policy, and `threshold` has no effect; the page disables the threshold slider.
The character n-gram LM also returns `words`, one score per word (positive = looks Korean).

The server keeps the models in memory and runs the requests for one model one at a time. On a CPU
a request with a few names takes well under a second with any of them; for Qwen3 + LoRA a GPU is
only worth it for large batches, and the other two always run on the CPU.

Memory, measured on a CPU after a 1,000-name request: about 4.1 GB with all three models, 3.0 GB
with `MODELS=qwen3_lora`, 1.1 GB with `MODELS=charlm` and 0.8 GB with `MODELS=svm` (the last two
figures include about 0.7 GB for the libraries). The character n-gram LM file is about 400 MB on
disk and has to be downloaded and unpickled at startup, so allow for more than its file size in
RAM. On a small machine set `MODELS=qwen3_lora` for the light setup; the page then shows the other
models as not loaded.

## Run locally

From the repository root, after `./setup.sh`:

```bash
uv run --group web python web/app.py
```

Open http://localhost:8000. The Qwen3 + LoRA model is taken from `models/` if `setup.sh` downloaded
it, otherwise from the Hugging Face Hub. The SVM and the character n-gram LM are taken from
`results/svm/model/model.joblib` and `results/charlm/model/model.pkl` if they exist (they do after
training), otherwise from the same Hub repo. A model that fails to load does not stop the server:
the others are served, and `/api/info` and `/api/health` report the error.

## Deploy on another server

### Docker (recommended)

Needs Docker with the Compose plugin. Nothing else has to be installed on the host.

```bash
git clone https://github.com/yojun313/NameClassfier.git
cd NameClassfier
docker compose -f web/docker-compose.yml up -d --build
```

The image contains only `predict.py`, `src/svm`, `src/charlm` and `web/`, with the CPU build of
PyTorch (`web/Dockerfile.dockerignore` keeps everything else out of the build context). On first
start the container downloads the models (1.2 GB, 0.4 GB and 11 MB) into the `hf-cache` volume;
later restarts reuse them. Check progress with `docker compose -f web/docker-compose.yml logs -f`;
the app answers once `/api/health` returns 200.

Settings are passed as environment variables, for example in a `.env` file next to
`docker-compose.yml` (that is, `web/.env`):

| Variable | Default | Meaning |
|---|---|---|
| `PUBLISH_PORT` | `8000` | port on the host |
| `MODELS` | `qwen3_lora,svm,charlm` | models to serve; `qwen3_lora` alone is the light setup |
| `MODEL` | `yojun313/korean-name-pattern-classification` | Qwen3 + LoRA: Hub repo id, or `/model` with the volume line uncommented |
| `SVM_MODEL` | empty | path of a `model.joblib`; empty: `results/svm/model/` if present, else the Hub |
| `CHARLM_MODEL` | empty | path of a `model.pkl`; empty: `results/charlm/model/` if present, else the Hub |
| `DEVICE` | `auto` | `auto`, `cpu` or `cuda`, for Qwen3 + LoRA |
| `MAX_NAMES` | `1000` | names per request |
| `ALLOW_ORIGINS` | empty | comma-separated origins allowed to call the API from other sites |
| `HF_TOKEN` | empty | only needed if the Hub repo is private |
| `TORCH_INDEX` | CPU wheels | build argument; `https://download.pytorch.org/whl/cu126` for CUDA |

For a GPU, set `TORCH_INDEX` to the CUDA index, uncomment the `deploy` block in
`docker-compose.yml`, and install the NVIDIA Container Toolkit on the host.

To build and run without Compose:

```bash
docker build -f web/Dockerfile -t name-pattern-web .
docker run -d -p 8000:8000 -v name-pattern-cache:/cache --name name-pattern-web name-pattern-web
```

### Without Docker

```bash
git clone https://github.com/yojun313/NameClassfier.git /opt/NameClassfier
cd /opt/NameClassfier
./setup.sh --no-test
uv sync --locked --group web
cp web/.env.example web/.env      # adjust PORT, MODEL, ...
uv run --group web python web/app.py
```

To keep it running, `web/deploy/name-pattern-web.service` is a systemd unit (edit `User` and
`WorkingDirectory` first).

### HTTPS

Run the app on `127.0.0.1` or behind a firewall and put a reverse proxy in front of it.
`web/deploy/nginx.conf` is an example for nginx with a Let's Encrypt certificate. The app reads
`X-Forwarded-*` headers, so links and redirects use the public address.

## Settings

The app reads environment variables, and `web/.env` if it exists (variables already set in the
environment win). See `web/.env.example` for every key. Unknown keys in `web/.env` are rejected
at startup so that typos do not pass silently, and so is an unknown id in `MODELS`.

If `MODELS` leaves out `qwen3_lora`, the first model in the list becomes the default for requests
without `model`. `/api/health` returns 200 when the default model is loaded.

The SVM and the character n-gram LM are scikit-learn pickles: `scikit-learn` is pinned to the
version they were saved with, and the server should only be pointed at model files you trust.

## Notes for operators

- There are no accounts and no rate limit. If the server is public, put limits in the reverse
  proxy (for nginx, `limit_req`).
- The server stores nothing: names are not logged beyond the standard access log line, which
  contains the URL. `GET /api/classify?name=` puts the name in that URL; the page itself uses POST.
- The output describes how a name is written. Do not use it to make decisions about individuals.

## Updating the Results page

`static/results.json` is generated for all three models from the shared-test evaluation in
`results/<method>/evaluation/shared-test-include/` (`metrics.json`, `predictions.jsonl`,
`truth.jsonl`):

```bash
uv run python tools/build_web_results.py
```

`/api/info` takes its headline metrics from the same file.
