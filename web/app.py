"""Web app for the Korean name-pattern classifier.

    uv run --group web python web/app.py            # from the repository root
    docker compose -f web/docker-compose.yml up     # see web/README.md

Settings come from environment variables, or from web/.env if it exists (see web/.env.example).
"""

import json
import logging
import os
import pickle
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
sys.path.insert(0, str(ROOT / "src"))  # the svm and charlm packages
from predict import HUB_REPO, LABELS, NameClassifier, resolve_model  # noqa: E402

log = logging.getLogger("uvicorn.error")
VERSION = "1.1.0"
SETTINGS = (
    "HOST",
    "PORT",
    "MODELS",
    "MODEL",
    "SVM_MODEL",
    "CHARLM_MODEL",
    "DEVICE",
    "MAX_NAMES",
    "MAX_NAME_LENGTH",
    "ALLOW_ORIGINS",
    "LOG_LEVEL",
    "HF_TOKEN",
    "PUBLISH_PORT",
    "TORCH_INDEX",
)  # the last two are only used by docker-compose.yml
SVM_NOTE = (
    "The SVM gives margins, not probabilities: score is 1 or 0 from the predicted "
    "class, and threshold has no effect."
)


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


def model_file(setting, method, filename):
    """Explicit setting, then results/<method>/model/ in the repository, then the Hub."""
    if os.environ.get(setting):
        return os.environ[setting]
    local = ROOT / "results" / method / "model" / filename
    if local.is_file():
        return str(local)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(HUB_REPO, f"{method}/{filename}")


class Model:
    """One classifier in memory; inference calls are serialized."""

    id = name = author = None
    output = "probabilities"

    def __init__(self):
        self.lock = threading.Lock()
        self.classifier = None
        self.source = None
        self.device = None
        self.error = None
        self.loaded_in = None

    def load(self):
        """Load the model. A failure is kept for /api/health and /api/info."""
        start = time.perf_counter()
        try:
            self.classifier = self.read()
            self.loaded_in = round(time.perf_counter() - start, 1)
            log.info("%s loaded in %s s from %s", self.id, self.loaded_in, self.source)
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"
            log.exception("%s failed to load", self.id)

    def classify(self, names):
        """One dict per name with `class` and `p` or `margins` (plus optional fields)."""
        if self.classifier is None:
            raise HTTPException(
                503, f"Model {self.id} is not available: {self.error or 'loading'}"
            )
        with self.lock:
            return self.run(names)

    def status(self):
        if self.classifier is not None:
            return "ok"
        return "error" if self.error else "loading"

    def describe(self):
        source = self.source
        if source and Path(source).exists():  # do not publish server paths
            source = Path(source).name
        return {
            "id": self.id,
            "name": self.name,
            "author": self.author,
            "output": self.output,
            "status": self.status(),
            "loaded": self.classifier is not None,
            "error": self.error,
            "source": source,
            "device": self.device,
            "loaded_in_seconds": self.loaded_in,
            "note": SVM_NOTE if self.output == "margins" else None,
        }


class QwenModel(Model):
    id, name, author = "qwen3_lora", "Qwen3-0.6B + LoRA", "Yojun Moon"

    def read(self):
        self.source = resolve_model(os.environ.get("MODEL") or None)
        device = os.environ.get("DEVICE") or None
        classifier = NameClassifier(self.source, None if device == "auto" else device)
        self.device = str(classifier.device)
        return classifier

    def run(self, names):
        out = []
        for p in self.classifier.probabilities(names):
            out.append({"class": max(range(3), key=p.__getitem__), "p": p})
        return out


class SvmModel(Model):
    id, name, author = "svm", "Linear SVM", "Minsu Kim"
    output = "margins"

    def read(self):
        import svm

        self.source = model_file("SVM_MODEL", "svm", "model.joblib")
        self.device = "cpu"
        return svm.load(self.source)

    def run(self, names):
        import svm

        classes = self.classifier["classifier"].classes_
        return [
            {"class": int(classes[m.argmax()]), "margins": [float(x) for x in m]}
            for m in svm.margins(self.classifier, names)
        ]


class CharlmModel(Model):
    id, name, author = "charlm", "Character n-gram LM", "Mose Kim"

    def read(self):
        import charlm  # noqa: F401  (the pickle refers to this package)

        self.source = model_file("CHARLM_MODEL", "charlm", "model.pkl")
        self.device = "cpu"
        with open(self.source, "rb") as f:
            return pickle.load(f)

    def run(self, names):
        from charlm.normalize import normalize

        clf = self.classifier
        out = [
            {"class": int(p.argmax()), "p": [float(x) for x in p]}
            for p in clf.predict_proba(names)
        ]
        if getattr(clf, "words", None):
            # Per-word evidence: positive = the word looks Korean.
            norms = [normalize(n) for n in names]
            for row, norm, scores in zip(out, norms, clf.words.word_scores(norms)):
                row["words"] = [
                    {"word": w, "score": round(float(s), 3)}
                    for w, s in zip(norm.split(), scores)
                ]
        return out


AVAILABLE = {cls.id: cls for cls in (QwenModel, SvmModel, CharlmModel)}


def enabled_models():
    ids = [m.strip() for m in os.environ.get("MODELS", "").split(",") if m.strip()]
    ids = list(dict.fromkeys(ids)) or list(AVAILABLE)
    unknown = [m for m in ids if m not in AVAILABLE]
    if unknown:
        raise ValueError(
            f"MODELS: unknown model {unknown[0]!r}; choose from {', '.join(AVAILABLE)}"
        )
    return ids


ENABLED = enabled_models()
# Used when a request names no model.
DEFAULT_MODEL = "qwen3_lora" if "qwen3_lora" in ENABLED else ENABLED[0]


def headline_metrics():
    """Shared-test figures per model, from the file behind the Results page."""
    try:
        data = json.loads((HERE / "static/results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    keys = ("macro_f1", "accuracy", "f1_include", "f1_exclude")
    return {
        model: {
            "test_set": data["test_set"]["name"],
            "rows": data["test_set"]["rows"],
            **{key: m["shared"][key] for key in keys},
            "errors": len(m["errors"]),
        }
        for model, m in data.get("models", {}).items()
    }


@asynccontextmanager
async def lifespan(app):
    app.state.models = {model: AVAILABLE[model]() for model in ENABLED}
    app.state.metrics = headline_metrics()
    for model in app.state.models.values():
        model.load()  # never raises: one failure does not take the others down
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
            "default-src 'self'; img-src 'self' data:; style-src 'self'; "
            "script-src 'self'; frame-ancestors 'none'"
        )
    return response


class ClassifyRequest(BaseModel):
    names: list[str] = Field(min_length=1, description="Romanized names, one per item")
    policy: str = Field("include", pattern="^(include|exclude)$")
    threshold: float = Field(0.5, ge=0, le=1)
    model: str | None = Field(
        None, description="qwen3_lora, svm or charlm; the server's default if omitted"
    )


def pick_model(models, model_id):
    model_id = model_id or DEFAULT_MODEL
    if model_id not in AVAILABLE:
        raise HTTPException(
            422, f"Unknown model {model_id!r}. Choose from: {', '.join(AVAILABLE)}."
        )
    if model_id not in models:
        raise HTTPException(
            503,
            f"Model {model_id} is not enabled on this server. "
            f"Enabled: {', '.join(models)}.",
        )
    return models[model_id]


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
    korean_classes = (1, 2) if policy == "include" else (1,)
    rows = []
    for name, out in zip(names, model.classify(names)):
        cls, p = out["class"], out.get("p")
        row = {"name": name, "class": cls, "label": LABELS[cls]}
        if p is None:  # margins only: the decision is the predicted class
            row["p"] = None
            row["margins"] = [round(x, 6) for x in out["margins"]]
            row["score"] = 1.0 if cls in korean_classes else 0.0
            row["korean"] = cls in korean_classes
        else:
            score = sum(p[c] for c in korean_classes)
            row["p"] = [round(x, 6) for x in p]
            row["score"] = round(score, 6)
            row["korean"] = score >= threshold
        if "words" in out:
            row["words"] = out["words"]
        rows.append(row)
    response = {"model": model.id, "policy": policy, "threshold": threshold}
    if model.output == "margins":
        response["note"] = SVM_NOTE
    response["results"] = rows
    response["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 1)
    return response


@app.post("/api/classify")
def classify_post(body: ClassifyRequest, request: Request):
    """Classify a list of names with one model.

    Probability models return p = [P(0), P(1), P(2)]. The SVM returns p = null and
    margins instead; its score is 1 or 0 and threshold has no effect.
    """
    model = pick_model(request.app.state.models, body.model)
    return classify(body.names, body.policy, body.threshold, model)


@app.get("/api/classify")
def classify_get(
    name: str,
    request: Request,
    policy: str = "include",
    threshold: float = 0.5,
    model: str | None = None,
):
    """Classify one name, for quick checks from a browser or curl."""
    if policy not in ("include", "exclude") or not 0 <= threshold <= 1:
        raise HTTPException(
            422, "policy must be include or exclude, threshold between 0 and 1"
        )
    return classify(
        [name], policy, threshold, pick_model(request.app.state.models, model)
    )


@app.get("/api/info")
def info(request: Request):
    models = request.app.state.models
    described = [
        {**m.describe(), "metrics": request.app.state.metrics.get(m.id)}
        for m in models.values()
    ]
    default = next(m for m in described if m["id"] == DEFAULT_MODEL)
    return {
        "version": VERSION,
        "default_model": DEFAULT_MODEL,
        "models": described,
        # The next three describe the default model (kept from the one-model API).
        "model": default["source"],
        "device": default["device"],
        "loaded_in_seconds": default["loaded_in_seconds"],
        "hub_repo": HUB_REPO,
        "classes": LABELS,
        "max_names": MAX_NAMES,
        "max_name_length": MAX_NAME_LENGTH,
    }


@app.get("/api/health")
def health(request: Request):
    """200 when the default model is loaded; the body reports every model."""
    models = request.app.state.models
    default = models[DEFAULT_MODEL]
    body = {
        "status": default.status(),
        "detail": default.error,
        "models": {
            m.id: {"status": m.status(), "detail": m.error} for m in models.values()
        },
    }
    return JSONResponse(body, status_code=200 if body["status"] == "ok" else 503)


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
