# Build from the repository root:
#   docker build -f web/Dockerfile -t name-pattern-web .
# CUDA build of PyTorch instead of CPU:
#   docker build -f web/Dockerfile --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 -t name-pattern-web .
FROM python:3.11-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.8.0

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface \
    HOST=0.0.0.0 \
    PORT=8000

WORKDIR /app
COPY web/requirements.txt web/requirements.txt
RUN pip install "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX}" \
 && pip install -r web/requirements.txt

COPY predict.py .
# The svm and charlm packages; their model files are read through pickle and need them.
COPY src/svm src/svm
COPY src/charlm src/charlm
COPY web/app.py web/
COPY web/static web/static

RUN useradd --create-home --uid 10001 app && mkdir -p /cache && chown app /cache
USER app
VOLUME ["/cache"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=300s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/health', timeout=4)"

CMD ["python", "web/app.py"]
