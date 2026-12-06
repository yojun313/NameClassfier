# Web app

A small FastAPI server and a static page for the Qwen3 + LoRA classifier.

- **Classify**: paste names or load a `.txt` / `.csv` file (up to 20,000 names), switch between the
  include and exclude policy, move the threshold, sort and filter the table, and download the
  results as CSV or JSON. Changing the policy or threshold does not call the server again.
  Recent inputs are kept in the browser's local storage only.
- **Results**: test-set metrics, confusion matrix, accuracy by kind of name, and a searchable list
  of all 122 misclassified names. This page reads `static/results.json` and needs no model.
- **API**: `POST /api/classify`, `GET /api/classify?name=`, `GET /api/info`, `GET /api/health`,
  with interactive documentation at `/api/docs`.

The server keeps one model in memory and runs requests one at a time. On a CPU a request with a
few names takes well under a second; a GPU is only worth it for large batches.

## Run locally

From the repository root, after `./setup.sh`:

```bash
uv run --group web python web/app.py
```

Open http://localhost:8000. The model is taken from `models/` if `setup.sh` downloaded it,
otherwise from the Hugging Face Hub.

## Deploy on another server

### Docker (recommended)

Needs Docker with the Compose plugin. Nothing else has to be installed on the host.

```bash
git clone https://github.com/yojun313/NameClassfier.git
cd NameClassfier
docker compose -f web/docker-compose.yml up -d --build
```

The image contains only `predict.py` and `web/`, with the CPU build of PyTorch. On first start the
container downloads the model (1.2 GB) into the `hf-cache` volume; later restarts reuse it. Check
progress with `docker compose -f web/docker-compose.yml logs -f`; the app answers once
`/api/health` returns 200.

Settings are passed as environment variables, for example in a `.env` file next to
`docker-compose.yml` (that is, `web/.env`):

| Variable | Default | Meaning |
|---|---|---|
| `PUBLISH_PORT` | `8000` | port on the host |
| `MODEL` | `yojun313/korean-name-pattern-qwen3-0.6b` | Hub repo id, or `/model` with the volume line uncommented |
| `DEVICE` | `auto` | `auto`, `cpu` or `cuda` |
| `MAX_NAMES` | `1000` | names per request |
| `ALLOW_ORIGINS` | empty | comma-separated origins allowed to call the API from other sites |
| `HF_TOKEN` | empty | only needed if `MODEL` is a private repo |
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
at startup so that typos do not pass silently.

## Notes for operators

- There are no accounts and no rate limit. If the server is public, put limits in the reverse
  proxy (for nginx, `limit_req`).
- The server stores nothing: names are not logged beyond the standard access log line, which
  contains the URL. `GET /api/classify?name=` puts the name in that URL; the page itself uses POST.
- The output describes how a name is written. Do not use it to make decisions about individuals.

## Updating the Results page

`static/results.json` is generated from the per-name predictions of the shared-test evaluation:

```bash
uv run python tools/qwen3_lora/build_web_results.py
```
