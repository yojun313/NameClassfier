"""Web app for the Korean name-pattern classifier.

    uv run --group web python web/app.py            # from the repository root
    docker compose -f web/docker-compose.yml up     # see web/README.md

Settings come from environment variables, or from web/.env if it exists (see web/.env.example).
"""

import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from predict import HUB_REPO, LABELS, NameClassifier, resolve_model  # noqa: E402

VERSION = "1.0.0"
SETTINGS = (
    "HOST",
    "PORT",
    "MODEL",
    "DEVICE",
    "MAX_NAMES",
    "MAX_NAME_LENGTH",
    "ALLOW_ORIGINS",
    "LOG_LEVEL",
    "HF_TOKEN",
    "PUBLISH_PORT",
    "TORCH_INDEX",
)  # the last two are only used by docker-compose.yml


def load_env_file(path=HERE / ".env"):
    """Read KEY=VALUE lines. Variables already set in the environment win."""
    if not path.is_file():
        return
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if not sep or key not in SETTINGS:
            raise ValueError(f"{path}:{number}: unknown setting {key!r}")
        os.environ.setdefault(key, value)


load_env_file()
MAX_NAMES = int(os.environ.get("MAX_NAMES", "1000"))
MAX_NAME_LENGTH = int(os.environ.get("MAX_NAME_LENGTH", "120"))


class Model:
    """One classifier in memory; inference calls are serialized."""

    def __init__(self):
        self.source = resolve_model(os.environ.get("MODEL") or None)
        self.device = os.environ.get("DEVICE") or None
        if self.device == "auto":
            self.device = None
        self.lock = threading.Lock()
        self.classifier = None
        self.error = None
        self.loaded_in = None

    def load(self):
        start = time.perf_counter()
        try:
            self.classifier = NameClassifier(self.source, self.device)
            self.loaded_in = round(time.perf_counter() - start, 1)
        except (
            Exception
        ) as error:  # reported by /api/health instead of crashing the server
            self.error = f"{type(error).__name__}: {error}"
            raise

    def probabilities(self, names):
        if self.classifier is None:
            raise HTTPException(503, self.error or "The model is still loading.")
        with self.lock:
            return self.classifier.probabilities(names)


@asynccontextmanager
async def lifespan(app):
    app.state.model = Model()
    app.state.model.load()
    yield


app = FastAPI(
    title="Korean name-pattern classifier",
    version=VERSION,
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)
if os.environ.get("ALLOW_ORIGINS"):
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[o.strip() for o in os.environ["ALLOW_ORIGINS"].split(",")],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "same-origin"
    if not request.url.path.startswith("/api/docs"):
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; frame-ancestors 'none'"
        )
    return response


class ClassifyRequest(BaseModel):
    names: list[str] = Field(min_length=1, description="Romanized names, one per item")
    policy: str = Field("include", pattern="^(include|exclude)$")
    threshold: float = Field(0.5, ge=0, le=1)


def classify(names, policy, threshold, model):
    names = [" ".join(n.split()) for n in names]
    if any(not n for n in names):
        raise HTTPException(422, "Empty names are not allowed.")
    if len(names) > MAX_NAMES:
        raise HTTPException(413, f"At most {MAX_NAMES} names per request.")
    long = next((n for n in names if len(n) > MAX_NAME_LENGTH), None)
    if long:
        raise HTTPException(
            422, f"Name longer than {MAX_NAME_LENGTH} characters: {long[:40]}..."
        )
    start = time.perf_counter()
    rows = []
    for name, p in zip(names, model.probabilities(names)):
        cls = max(range(3), key=p.__getitem__)
        score = p[1] + p[2] if policy == "include" else p[1]
        rows.append(
            {
                "name": name,
                "class": cls,
                "label": LABELS[cls],
                "p": [round(x, 6) for x in p],
                "score": round(score, 6),
                "korean": score >= threshold,
            }
        )
    return {
        "policy": policy,
        "threshold": threshold,
        "results": rows,
        "elapsed_ms": round((time.perf_counter() - start) * 1000, 1),
    }


@app.post("/api/classify")
def classify_post(body: ClassifyRequest, request: Request):
    """Classify a list of names. Probabilities are [P(0), P(1), P(2)]."""
    return classify(body.names, body.policy, body.threshold, request.app.state.model)


@app.get("/api/classify")
def classify_get(
    name: str, request: Request, policy: str = "include", threshold: float = 0.5
):
    """Classify one name, for quick checks from a browser or curl."""
    if policy not in ("include", "exclude") or not 0 <= threshold <= 1:
        raise HTTPException(
            422, "policy must be include or exclude, threshold between 0 and 1"
        )
    return classify([name], policy, threshold, request.app.state.model)


@app.get("/api/info")
def info(request: Request):
    model = request.app.state.model
    device = str(model.classifier.device) if model.classifier else None
    source = (
        model.source if not Path(model.source).exists() else Path(model.source).name
    )
    return {
        "version": VERSION,
        "model": source,
        "hub_repo": HUB_REPO,
        "device": device,
        "classes": LABELS,
        "max_names": MAX_NAMES,
        "max_name_length": MAX_NAME_LENGTH,
        "loaded_in_seconds": model.loaded_in,
    }


@app.get("/api/health")
def health(request: Request):
    model = request.app.state.model
    if model.classifier is None:
        return JSONResponse(
            {"status": "error" if model.error else "loading", "detail": model.error},
            status_code=503,
        )
    return {"status": "ok"}


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(
        HERE / "static/index.html", headers={"Cache-Control": "no-cache"}
    )


def main():
    import uvicorn

    uvicorn.run(
        app,
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        log_level=os.environ.get("LOG_LEVEL", "info"),
        proxy_headers=True,
        forwarded_allow_ips="*",
    )


if __name__ == "__main__":
    main()
