#!/usr/bin/env bash
# One-step setup: install dependencies, download the model, run a smoke test.
#
#   ./setup.sh            # everything
#   ./setup.sh --no-test  # skip the smoke test
#
# Needs uv (https://docs.astral.sh/uv/). The model is public, so no Hugging Face token is
# required; set HF_TOKEN only if you point MODEL_REPO at a private repo.
set -euo pipefail
cd "$(dirname "$0")"

MODEL_REPO="${MODEL_REPO:-yojun313/korean-name-pattern-classification}"
MODEL_ROOT="models/${MODEL_REPO##*/}"
MODEL_DIR="${MODEL_ROOT}/qwen3_lora"   # the repo holds one folder per method

if ! command -v uv >/dev/null 2>&1; then
  echo "uv is not installed. Install it first:" >&2
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
  exit 1
fi

echo "[1/3] Installing Python dependencies"
uv sync --locked

echo "[2/3] Downloading ${MODEL_REPO} to ${MODEL_DIR}"
uv run python - "$MODEL_REPO" "$MODEL_ROOT" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo, target = sys.argv[1:3]
snapshot_download(repo, local_dir=target, allow_patterns=[f"qwen3_lora/{p}" for p in ("*.json", "*.txt", "*.jinja", "model.safetensors")])
PY

if [[ "${1:-}" == "--no-test" ]]; then
  echo "Done. Try: uv run python predict.py \"David Kim\""
  exit 0
fi

echo "[3/3] Smoke test"
uv run python predict.py --model "$MODEL_DIR" "Kim Minsoo" "Min-soo Kim" "David Kim" "Wei Zhang" "Susan Gilbert"

cat <<'MSG'

Setup finished.
  uv run python predict.py "Jihoon Park" "Grace Lee"          classify names
  uv run python predict.py                                    interactive prompt
  uv run python predict.py --eval testsets/shared-test-set/test.jsonl
                                                              reproduce the test-set scores
MSG
