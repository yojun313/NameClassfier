"""Train, select and evaluate the character n-gram LM classifier on the project dataset.

  python tools/charlm/run_experiment.py tune    # stage 1 (train + validation): n, class-0 mixture, dedup
  python tools/charlm/run_experiment.py words   # stage 2 (train + validation): per-word score features and their n
  python tools/charlm/run_experiment.py final   # refit the frozen config, calibrate on validation, score test sets ONCE

Everything is written to --out (default runs/charlm/), in the layout of the Qwen runs:

  model/model.pkl                       the fitted classifier
  evaluation/<test>-<policy>/           metrics.json, predictions.jsonl, truth.jsonl (see src/evaluation_output.py)
  evaluation/summary.json               breakdowns, the whole-name-only ablation and the binary benchmark
  evaluation/benchmark_predictions.csv  per-name predictions on the binary benchmark
  selected_config.json, val_tuning*.csv the validation choices

`final` takes selected_config.json from --out, or from results/charlm/ when --out has none.

All selection uses 2-fold cross-validation over validation halves (split by name group): calibrate on one half,
score the other. Rule fixed in advance: highest macro-F1; within 0.0005, lower log loss, then smaller n.
"""

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from charlm import (
    NamePatternClassifier,
    PerWordScores,
    WholeNameLMs,
    feature_matrix,
    make_calibrator,
)  # noqa: E402
from charlm.classifier import subgroup  # noqa: E402
from charlm.normalize import normalize  # noqa: E402
from evaluation_output import read_rows, write_evaluation  # noqa: E402

T0 = time.time()
log = lambda *x: print(f"[{time.time() - T0:6.0f}s]", *x, flush=True)


# ---------------------------------------------------------------- data
def load(path, cache_dir):
    """Read a dataset JSONL file into a DataFrame (cached as pickle)."""
    path = Path(path)
    # The file size is part of the cache name, so a rebuilt dataset is read again.
    cache = cache_dir / f"{path.parent.name}_{path.stem}_{path.stat().st_size}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    rows = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        rows.append(
            (
                r["text"],
                r["pattern_class"],
                r["source"],
                r["is_synthetic"],
                r.get("country"),
                r["class_basis"],
                r["group_id"],
                r.get("aug_style"),
                r.get("stratum"),
            )
        )
    D = pd.DataFrame(
        rows,
        columns=[
            "text",
            "y",
            "source",
            "synthetic",
            "country",
            "basis",
            "group_id",
            "aug_style",
            "stratum",
        ],
    )
    D["norm"] = D.text.map(normalize)
    D["sub"] = [subgroup(y, c) for y, c in zip(D.y, D.country)]
    D.to_pickle(cache)
    return D


def halves(group_ids):
    return np.array(
        [int(hashlib.md5(g.encode()).hexdigest(), 16) % 2 for g in group_ids]
    )


def cv_eval(ll, y, h, word_feats=None):
    """2-fold over validation halves: fit the calibration on one half, score the other."""
    X = feature_matrix(ll, word_feats)
    prob = np.zeros((len(y), 3))
    for k in (0, 1):
        prob[h == k] = (
            make_calibrator().fit(X[h != k], y[h != k]).predict_proba(X[h == k])
        )
    pred = prob.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, labels=[0, 1, 2], zero_division=0
    )
    return dict(
        macro_f1=f1_score(y, pred, average="macro"),
        acc=float((pred == y).mean()),
        logloss=log_loss(y, prob),
        f1_0=f[0],
        f1_1=f[1],
        f1_2=f[2],
        r_2=r[2],
        p_2=p[2],
    )


# ---------------------------------------------------------------- stage 1
def tune(a):
    TR, VA = (
        load(a.data / "train.jsonl", a.cache),
        load(a.data / "validation.jsonl", a.cache),
    )
    log(f"train {len(TR):,}  validation {len(VA):,}  (test not loaded)")
    y, h = VA.y.values, halves(VA.group_id.values)
    rows = []
    for dedup in (True, False):
        for mixture in (True, False):
            t = time.time()
            m = WholeNameLMs(nmax=8, mixture=mixture, dedup=dedup).fit(TR)
            fit_s = time.time() - t
            for n in (4, 5, 6, 7, 8):
                r = dict(
                    dedup=dedup,
                    mixture=mixture,
                    n=n,
                    fit_s=round(fit_s, 1),
                    **cv_eval(m.loglik(VA.norm.values, n), y, h),
                )
                rows.append(r)
                log(
                    " ".join(
                        f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                        for k, v in r.items()
                    )
                )
    R = pd.DataFrame(rows)
    R.to_csv(a.out / "val_tuning.csv", index=False)
    near = R[R.macro_f1 >= R.macro_f1.max() - 0.0005]
    best = near.sort_values(["logloss", "n"]).iloc[0]
    cfg = dict(dedup=bool(best.dedup), mixture=bool(best.mixture), n=int(best.n))
    (a.out / "selected_config.json").write_text(json.dumps(cfg, indent=1))
    log("SELECTED (validation only):", cfg)


# ---------------------------------------------------------------- stage 2
def words(a):
    cfg = json.loads((a.out / "selected_config.json").read_text())
    TR, VA = (
        load(a.data / "train.jsonl", a.cache),
        load(a.data / "validation.jsonl", a.cache),
    )
    y, h = VA.y.values, halves(VA.group_id.values)
    ll = (
        WholeNameLMs(nmax=cfg["n"], mixture=cfg["mixture"], dedup=cfg["dedup"])
        .fit(TR)
        .loglik(VA.norm.values, cfg["n"])
    )
    pw = PerWordScores(8).fit(TR)
    rows = [dict(variant="whole-name LMs only", words_n=0, **cv_eval(ll, y, h))]
    for wn in (4, 5, 6, 7):
        rows.append(
            dict(
                variant=f"+ per-word scores (n={wn})",
                words_n=wn,
                **cv_eval(ll, y, h, pw.features(VA.norm.values, wn)),
            )
        )
        log(rows[-1])
    R = pd.DataFrame(rows)
    R.to_csv(a.out / "val_tuning_words.csv", index=False)
    best = R.iloc[R.macro_f1.idxmax()]
    cfg["words_n"] = (
        int(best.words_n) if best.macro_f1 >= R.macro_f1.iloc[0] + 0.0005 else 0
    )
    (a.out / "selected_config.json").write_text(json.dumps(cfg, indent=1))
    log("SELECTED (validation only):", cfg)


# ---------------------------------------------------------------- evaluation
def report(D, prob, name):
    y, pred = D.y.values, prob.argmax(1)
    p, r, f, s = precision_recall_fscore_support(
        y, pred, labels=[0, 1, 2], zero_division=0
    )
    out = dict(
        set=name,
        n=len(y),
        macro_f1=f1_score(y, pred, average="macro"),
        acc=float((pred == y).mean()),
        logloss=log_loss(y, prob, labels=[0, 1, 2]),
        per_class={
            c: dict(precision=p[c], recall=r[c], f1=f[c], support=int(s[c]))
            for c in (0, 1, 2)
        },
        confusion=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
    )
    D = D.assign(pred=pred, ok=pred == y)
    out["real_vs_synthetic"] = {
        ("synthetic" if k else "real"): dict(n=int(len(g)), acc=float(g.ok.mean()))
        for k, g in D.groupby("synthetic")
    }
    c2 = D[D.y == 2]
    out["class2_recall_by_style"] = {
        k: dict(n=int(len(g)), recall=float(g.ok.mean()))
        for k, g in c2.groupby(c2.aug_style.fillna("source:" + c2.source))
    }
    if D.stratum.notna().any():
        out["by_stratum"] = {
            k: dict(n=int(len(g)), acc=float(g.ok.mean()))
            for k, g in D.groupby("stratum")
        }
    out["binary"] = {}
    for pol, score, ytrue in [
        ("include (1+2)", prob[:, 1] + prob[:, 2], np.isin(y, [1, 2])),
        ("exclude (1 only)", prob[:, 1], y == 1),
    ]:
        yb, kb = ytrue.astype(int), (score >= 0.5).astype(int)
        bp, br, bf, _ = precision_recall_fscore_support(yb, kb, average="binary")
        out["binary"][pol] = dict(
            precision=bp,
            recall=br,
            f1=bf,
            fp=int(((kb == 1) & (yb == 0)).sum()),
            fn=int(((kb == 0) & (yb == 1)).sum()),
        )
    return out


def final(a):
    config_file = a.out / "selected_config.json"
    if not config_file.exists():
        config_file.write_text(
            (ROOT / "results/charlm/selected_config.json").read_text()
        )
    cfg = json.loads(config_file.read_text())
    log("frozen config:", cfg)
    TR, VA = (
        load(a.data / "train.jsonl", a.cache),
        load(a.data / "validation.jsonl", a.cache),
    )
    t = time.time()
    clf = NamePatternClassifier(
        n=cfg["n"],
        words_n=cfg.get("words_n", 0),
        mixture=cfg["mixture"],
        dedup=cfg["dedup"],
    ).fit(TR, VA)
    fit_s = time.time() - t
    whole_only = make_calibrator().fit(
        feature_matrix(clf.whole.loglik(VA.norm.values, clf.n)), VA.y.values
    )
    (a.out / "model").mkdir(exist_ok=True)
    evaluation = a.out / "evaluation"
    evaluation.mkdir(exist_ok=True)
    with open(a.out / "model/model.pkl", "wb") as f:
        pickle.dump(clf, f)
    log(f"fit {fit_s:.1f}s; calibrated on validation; model saved")

    def evaluate(path, name, folder):
        D = load(path, a.cache)
        prob = clf.predict_proba(D.norm.values, normalized=True)
        rows = read_rows(path)
        if [r["text"] for r in rows] != D.text.tolist():
            raise ValueError(f"{path}: the cached table does not match the file")
        write_evaluation(evaluation, folder, path, rows, probabilities=prob)
        ablation = whole_only.predict_proba(
            feature_matrix(clf.whole.loglik(D.norm.values, clf.n))
        )
        return report(D, prob, name), report(
            D, ablation, name + ", whole-name LMs only"
        )

    res = dict(config=cfg, fit_s=fit_s)
    res["test"], res["test_whole_name_only"] = evaluate(
        a.data / "test.jsonl", "internal test", "internal-test"
    )
    if a.common and Path(a.common).exists():
        res["common"], res["common_whole_name_only"] = evaluate(
            a.common, "shared test set", "shared-test"
        )
        log(
            f"COMMON macro-F1 {res['common']['macro_f1']:.4f} (whole-name only {res['common_whole_name_only']['macro_f1']:.4f})"
        )
    if (
        a.benchmark and Path(a.benchmark).exists()
    ):  # binary Wikidata benchmark: Korean = class 1
        B = pd.DataFrame([json.loads(l) for l in open(a.benchmark, encoding="utf-8")])
        pb = clf.predict_proba(B.name.values)
        yb, kb = B.label.values, (pb.argmax(1) == 1).astype(int)
        p, r, f, _ = precision_recall_fscore_support(yb, kb, average="binary")
        res["benchmark_binary"] = dict(
            n=len(yb),
            precision=p,
            recall=r,
            f1=f,
            pr_auc=average_precision_score(yb, pb[:, 1]),
            roc_auc=roc_auc_score(yb, pb[:, 1]),
            fp=int(((kb == 1) & (yb == 0)).sum()),
            fn=int(((kb == 0) & (yb == 1)).sum()),
        )
        B.assign(pred=pb.argmax(1), p1=pb[:, 1])[
            ["name", "label", "pred", "p1", "category", "country"]
        ].to_csv(evaluation / "benchmark_predictions.csv", index=False)
    (evaluation / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    log(f"TEST macro-F1 {res['test']['macro_f1']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("stage", choices=["tune", "words", "final"])
    ap.add_argument("--data", type=Path, default=ROOT / "datasets/korean-name-patterns")
    ap.add_argument(
        "--common", type=Path, default=ROOT / "testsets/shared-test-set/test.jsonl"
    )
    ap.add_argument(
        "--benchmark", type=Path, default=ROOT / "testsets/binary-benchmark.jsonl"
    )
    ap.add_argument("--out", type=Path, default=ROOT / "runs/charlm")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    a.cache = a.out / "cache"
    a.cache.mkdir(exist_ok=True)
    {"tune": tune, "words": words, "final": final}[a.stage](a)
