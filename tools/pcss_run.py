"""Classify every PCSS author name with one method and compare with the scores PCSS already has.

    uv run --with pymongo --with sshtunnel --with "paramiko<4" python tools/pcss_run.py fetch --env <dir>/.env
    uv run python tools/pcss_run.py score qwen
    uv run --group svm python tools/pcss_run.py score svm
    uv run --group charlm python tools/pcss_run.py score charlm
    uv run python tools/pcss_run.py compare

`fetch` reads the PCSS database (read-only) and writes testsets/pcss/names.jsonl: every author name
PCSS has classified, the score of the external LLM API (Grok) where PCSS has one, and the class
the first released model gave. `score` writes `results/<method>/evaluation/pcss/`:

  summary.json        counts, speed, agreement with Grok and with the first released model
  predictions.jsonl   one row per name
  newly_korean.jsonl  Grok says not Korean (< 0.5), the model says Korean (include policy)
  no_longer_korean.jsonl   Grok says Korean (>= 0.5), the model does not

`compare` writes results/pcss_comparison.json: how the three methods agree with each other.
The names are real author names: the name list and the per-name files stay out of Git, the
summaries are tracked. The Grok scores are not ground truth; agreement is not accuracy.
"""

import argparse
import json
import os
import platform
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ROOT / "testsets/pcss/names.jsonl"
METHODS = {"qwen": "qwen3_lora", "svm": "svm", "charlm": "charlm"}
BANDS = [
    ("0", lambda s: s == 0),
    ("0.05-0.45", lambda s: 0 < s < 0.5),
    ("0.5-0.65", lambda s: 0.5 <= s < 0.85),
    ("0.85-0.98", lambda s: 0.85 <= s < 1),
    ("1", lambda s: s == 1),
]


def read_env(path):
    env = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip('"').strip("'")
    return env


def fetch(args):
    """Read names and scores. Only `find` is used; nothing is written to the database."""
    from pymongo import MongoClient

    env = read_env(args.env)
    tunnel = None
    host, port = env["MONGO_HOST"], int(env["MONGO_PORT"])
    if env.get("SSH_MONGO", "").lower() in ("1", "true", "yes"):
        from sshtunnel import SSHTunnelForwarder

        tunnel = SSHTunnelForwarder(
            (env["SSH_HOST"], int(env["SSH_PORT"])),
            ssh_username=env["SSH_USER"],
            ssh_pkey=os.path.expanduser(env["SSH_KEY"]),
            remote_bind_address=(host, port),
        )
        tunnel.start()
        host, port = "127.0.0.1", tunnel.local_bind_port
    client = MongoClient(
        host=host,
        port=port,
        username=env["MONGO_USER"],
        password=env["MONGO_PASSWORD"],
        authSource=env.get("MONGO_AUTH_DB") or "admin",
        directConnection=True,
    )
    try:
        db = client["pcss"]
        grok = {
            d["name"]: d["score"]
            for d in db.llm_names.find({}, {"_id": 0, "name": 1, "score": 1})
            if d.get("score") is not None
        }
        print(f"Grok scores: {len(grok):,}", flush=True)
        NAMES.parent.mkdir(parents=True, exist_ok=True)
        rows = with_score = 0
        with NAMES.open("w", encoding="utf-8") as out:
            cursor = db.name_class3.find(
                {}, {"_id": 0, "name": 1, "class": 1, "include": 1, "old_score": 1}
            ).batch_size(20000)
            for d in cursor:
                name = d.get("name")
                if not isinstance(name, str) or not name.strip():
                    continue
                score = grok.get(name, d.get("old_score"))
                row = {
                    "name": name,
                    "grok_score": score,
                    "first_release_class": d.get("class"),
                    "first_release_include": d.get("include"),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                rows += 1
                with_score += score is not None
        print(f"{rows:,} names, {with_score:,} with a Grok score -> {NAMES}")
    finally:
        client.close()
        if tunnel:
            tunnel.stop()


def load_names():
    with NAMES.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def qwen_worker(device, names, batch_size, queue):
    """One GPU: load, merge the adapter, classify. Puts (device, probabilities, timings)."""
    import torch

    sys.path.insert(0, str(ROOT))
    from predict import NameClassifier

    start = time.time()
    model = NameClassifier(str(ROOT / "results/qwen3_lora/model/final"), device)
    if hasattr(model.model, "merge_and_unload"):
        model.model = model.model.merge_and_unload().eval()
    model.probabilities(names[:batch_size], batch_size)  # warm-up, not timed
    torch.cuda.synchronize(device)
    loaded = time.time()
    out = model.probabilities(names, batch_size)
    torch.cuda.synchronize(device)
    queue.put(
        (
            device,
            out,
            {
                "device": torch.cuda.get_device_name(device),
                "names": len(names),
                "load_seconds": round(loaded - start, 1),
                "inference_seconds": round(time.time() - loaded, 1),
                "peak_memory_gib": round(
                    torch.cuda.max_memory_allocated(device) / 2**30, 2
                ),
            },
        )
    )


def classify(method, names, batch_size=2048):
    """Returns (classes, values, value name, timing). Values are probabilities or margins."""
    if method == "qwen":
        import torch
        import torch.multiprocessing as mp

        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        if not devices:
            raise SystemExit("The Qwen run needs a GPU")
        # Similar lengths in one batch (less padding), and the same mix on every GPU.
        order = sorted(range(len(names)), key=lambda i: len(names[i]))
        parts = [order[k :: len(devices)] for k in range(len(devices))]
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        start = time.time()
        workers = [
            ctx.Process(
                target=qwen_worker,
                args=(d, [names[i] for i in part], batch_size, queue),
            )
            for d, part in zip(devices, parts)
        ]
        for w in workers:
            w.start()
        values, per_device = [None] * len(names), []
        for _ in workers:
            device, out, timing = queue.get()
            for i, v in zip(parts[devices.index(device)], out):
                values[i] = v
            per_device.append(timing)
        for w in workers:
            w.join()
        inference = max(t["inference_seconds"] for t in per_device)
        timing = {
            "hardware": f"{len(devices)} x {per_device[0]['device']}, used in parallel",
            "precision": "bf16, LoRA adapter merged into the base model",
            "batch_size": batch_size,
            "wall_seconds": round(time.time() - start, 1),
            "inference_seconds": inference,
            "names_per_second": round(len(names) / inference),
            "names_per_second_per_gpu": round(len(names) / inference / len(devices)),
            "per_device": sorted(per_device, key=lambda t: t["names"]),
        }
        return [max(range(3), key=v.__getitem__) for v in values], values, "p", timing
    sys.path.insert(0, str(ROOT / "src"))
    hardware = (
        f"CPU ({platform.processor() or platform.machine()}), {os.cpu_count()} cores"
    )
    start = time.time()
    if method == "charlm":
        import pickle

        with open(ROOT / "results/charlm/model/model.pkl", "rb") as f:
            model = pickle.load(f)
        loaded = time.time()
        prob = model.predict_proba(names)
        classes, values, kind = prob.argmax(1).tolist(), prob.tolist(), "p"
    else:
        import svm

        bundle = svm.load(ROOT / "results/svm/model/model.joblib")
        loaded = time.time()
        margins = svm.margins(bundle, names)
        classes, values, kind = margins.argmax(1).tolist(), margins.tolist(), "margin"
    inference = time.time() - loaded
    timing = {
        "hardware": hardware,
        "wall_seconds": round(time.time() - start, 1),
        "inference_seconds": round(inference, 1),
        "names_per_second": round(len(names) / inference),
    }
    return classes, values, kind, timing


def korean(cls, values, kind, policy):
    if kind == "margin":
        return cls in ((1, 2) if policy == "include" else (1,))
    return (values[1] + values[2] if policy == "include" else values[1]) >= 0.5


def agreement(a, b):
    """Counts of two yes/no lists."""
    c = Counter(zip(a, b))
    n = len(a)
    return {
        "names": n,
        "same": c[True, True] + c[False, False],
        "share_same": (c[True, True] + c[False, False]) / n if n else None,
        "both_korean": c[True, True],
        "only_first": c[True, False],
        "only_second": c[False, True],
        "neither": c[False, False],
    }


def score(args):
    method = args.method
    out = ROOT / f"results/{METHODS[method]}/evaluation/pcss"
    out.mkdir(parents=True, exist_ok=True)
    rows = load_names()
    names = [r["name"] for r in rows]
    classes, values, kind, timing = classify(method, names)
    include = [korean(c, v, kind, "include") for c, v in zip(classes, values)]
    exclude = [korean(c, v, kind, "exclude") for c, v in zip(classes, values)]

    n = len(rows)
    by_class = Counter(classes)
    summary = {
        "method": METHODS[method],
        "names": n,
        "source": "PCSS author names (pcss.name_class3), Grok scores from pcss.llm_names",
        "speed": timing,
        "predicted_class": {
            str(c): {"names": by_class[c], "share": by_class[c] / n} for c in range(3)
        },
        "korean_include": sum(include),
        "korean_exclude": sum(exclude),
    }

    scored = [i for i, r in enumerate(rows) if r["grok_score"] is not None]
    grok_yes = [rows[i]["grok_score"] >= 0.5 for i in scored]
    summary["grok"] = {
        "rule": "Grok says Korean when its score is >= 0.5; first = Grok, second = this model",
        "names_without_score": n - len(scored),
        "include": agreement(grok_yes, [include[i] for i in scored]),
        "exclude": agreement(grok_yes, [exclude[i] for i in scored]),
        "by_grok_score": {
            label: {
                "names": sum(1 for i in scored if test(rows[i]["grok_score"])),
                "called_korean_include": sum(
                    include[i] for i in scored if test(rows[i]["grok_score"])
                ),
            }
            for label, test in BANDS
        },
        "only_model_by_class": dict(
            sorted(
                Counter(
                    str(classes[i])
                    for i, g in zip(scored, grok_yes)
                    if include[i] and not g
                ).items()
            )
        ),
    }
    first = [i for i, r in enumerate(rows) if r["first_release_include"] is not None]
    summary["first_release"] = {
        "rule": "include policy; first = the first released Qwen model, second = this model",
        **agreement(
            [rows[i]["first_release_include"] >= 0.5 for i in first],
            [include[i] for i in first],
        ),
    }
    no_score = [i for i, r in enumerate(rows) if r["grok_score"] is None]
    summary["names_without_grok_score"] = {
        "names": len(no_score),
        "korean_include": sum(include[i] for i in no_score),
    }

    with (
        (out / "predictions.jsonl").open("w", encoding="utf-8") as p,
        (out / "newly_korean.jsonl").open("w", encoding="utf-8") as new,
        (out / "no_longer_korean.jsonl").open("w", encoding="utf-8") as gone,
    ):
        for i, r in enumerate(rows):
            row = {
                "name": r["name"],
                "predicted_class": classes[i],
                **{f"{kind}_class{c}": round(values[i][c], 6) for c in range(3)},
                "korean_include": include[i],
                "korean_exclude": exclude[i],
                "grok_score": r["grok_score"],
                "first_release_class": r["first_release_class"],
            }
            line = json.dumps(row, ensure_ascii=False) + "\n"
            p.write(line)
            if r["grok_score"] is not None:
                if include[i] and r["grok_score"] < 0.5:
                    new.write(line)
                elif not include[i] and r["grok_score"] >= 0.5:
                    gone.write(line)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    g = summary["grok"]["include"]
    print(
        f"{method}: {n:,} names in {timing['inference_seconds']:.0f} s "
        f"({timing['names_per_second']:,}/s); classes "
        f"{by_class[0]:,} / {by_class[1]:,} / {by_class[2]:,}; same decision as Grok on "
        f"{g['share_same']:.2%} of {g['names']:,}"
    )


def compare(args):
    flags = {}
    for method, folder in METHODS.items():
        path = ROOT / f"results/{folder}/evaluation/pcss/predictions.jsonl"
        with path.open(encoding="utf-8") as handle:
            flags[folder] = [json.loads(line)["korean_include"] for line in handle]
    keys = list(flags)
    n = len(flags[keys[0]])
    votes = Counter(sum(flags[k][i] for k in keys) for i in range(n))
    result = {
        "names": n,
        "rule": "Korean under the include policy",
        "called_korean_by": {
            "all_three": votes[3],
            "two": votes[2],
            "one": votes[1],
            "none": votes[0],
        },
        "pairs": {
            f"{a} vs {b}": agreement(flags[a], flags[b])
            for i, a in enumerate(keys)
            for b in keys[i + 1 :]
        },
    }
    (ROOT / "results/pcss_comparison.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result["called_korean_by"]))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--env", required=True, help="env file with the database settings")
    s = sub.add_parser("score")
    s.add_argument("method", choices=list(METHODS))
    sub.add_parser("compare")
    args = parser.parse_args()
    {"fetch": fetch, "score": score, "compare": compare}[args.command](args)


if __name__ == "__main__":
    main()
