"""Train the linear SVM (role features + style-profile scores) from the project dataset.

    uv run --group svm python tools/svm/train.py              # prepare, then fit
    uv run --group svm python tools/svm/train.py prepare      # features only
    uv run --group svm python tools/svm/train.py fit          # fit on prepared features

Steps:
  1. surname list from the class-2 synthesis records in train (`aug_surname`)
  2. character TF-IDF (char_wb 1-4, min_df 3, 100k terms), counted on train
  3. K / C / W character models, counted three times without one fold each, and once on all of train
  4. training matrix: role vector + six scaled scores from the model that did not see the row
  5. LinearSVC(C=1, class_weight="balanced"), checked on validation, saved as model.joblib

Everything is written to --out (default runs/svm/model/). The training matrix needs about 3.5 GB of disk.
The settings are the ones fixed before the shared test set was scored; do not tune them on it.
"""

import os

# liblinear's result depends slightly on the thread count; the released model was fitted with 2.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import argparse  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from scipy.sparse import csr_matrix, hstack  # noqa: E402
from sklearn.exceptions import ConvergenceWarning  # noqa: E402
from sklearn.svm import LinearSVC  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from svm import tfidf  # noqa: E402
from svm.profiles import (  # noqa: E402
    NAMES,
    CharacterProfiles,
    FoldMap,
    StyleVectorizer,
    add_counts,
    donor,
    empty_counts,
    roman_word,
    scale_features,
)
from svm.roles import RoleVectorizer  # noqa: E402
from svm.text import batches, metric, normalize, surname_key  # noqa: E402

SVM = dict(
    C=1, class_weight="balanced", dual=False, tol=1e-4, max_iter=10000, random_state=42
)
T0 = time.time()


def log(*args):
    print(f"[{time.time() - T0:7.0f}s]", *args, flush=True)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def scan_train(train, test_set):
    """Surname list, linked name groups and donor counts; also checks for test overlap."""
    test_rows = [
        json.loads(s) for s in test_set.read_text(encoding="utf-8").splitlines()
    ]
    held = test_set.parent / "held_out_variants.jsonl"
    if held.exists():
        test_rows += [
            json.loads(s) for s in held.read_text(encoding="utf-8").splitlines()
        ]
    test_names = {normalize(r["text"]) for r in test_rows}
    test_groups = {r["group_id"] for r in test_rows}

    surnames, rows = set(), 0
    for batch in batches(train):
        for r in batch:
            rows += 1
            if normalize(r["text"]) in test_names or r["group_id"] in test_groups:
                raise ValueError(f"train line {rows} overlaps the shared test set")
            if "aug_surname" in r:
                surnames.add(surname_key(r["aug_surname"]))
    log(
        f"train: {rows:,} names, {len(surnames)} surnames, no overlap with the test set"
    )

    folds, sizes, counts = FoldMap(), [Counter(), Counter(), Counter()], Counter()
    for batch in batches(train):
        for r in batch:
            group = r["group_id"]
            if r.get("aug_given") and (token := roman_word(r["aug_given"])):
                folds.union("group:" + group, "given:" + token)
            item = donor(r, surnames)
            if item:
                kind, _, key = item
                if kind == 2:
                    folds.union("group:" + group, "given:" + key)
                sizes[kind][key] += 1
                counts[f"donor_rows_{'KCW'[kind]}"] += 1
    for key in list(folds.parents):
        folds.parents[key] = folds.root(key)
    return surnames, folds, sizes, {"rows": rows, **counts}


def prepare(args):
    out, train = args.out, args.data / "train.jsonl"
    manifest = read(args.data / "manifest.json")
    digest = sha256(train)
    if digest != manifest["splits"]["train"]["sha256"]:
        log("warning: train.jsonl does not match its manifest")

    surnames, folds, sizes, counts = scan_train(train, args.test_set)
    save(out / "surnames.json", sorted(surnames))

    log("fitting TF-IDF")
    vectorizer, n = tfidf.fit(train, log)
    roles = RoleVectorizer(vectorizer, surnames)
    log(
        f"TF-IDF: {len(vectorizer.vocabulary_):,} terms; role vector: {roles.n_features:,} features"
    )

    log("counting K / C / W character models per fold")
    stats = [empty_counts() for _ in range(3)]
    by_fold = np.zeros((3, 3), dtype=np.int64)
    for batch in batches(train):
        for r in batch:
            item = donor(r, surnames)
            if item:
                kind, tokens, key = item
                fold = folds.fold(r["group_id"])
                # each source group (K, C) or given name (W) adds weight 1 in total
                add_counts(stats[fold], kind, tokens, 1 / sizes[kind][key])
                by_fold[fold, kind] += 1
    assert np.all(by_fold > 0)
    held_out = [
        CharacterProfiles.from_counts(
            [sum(stats[f][k] for f in range(3) if f != skip) for k in range(4)]
        )
        for skip in range(3)
    ]
    full = CharacterProfiles.from_counts(
        [sum(stats[f][k] for f in range(3)) for k in range(4)]
    )
    del stats
    gc.collect()

    log("scoring training names with the model of the other two folds")
    raw = np.memmap(out / "scores.bin", dtype=np.float64, mode="w+", shape=(n, 6))
    total, squares, offset = np.zeros(6), np.zeros(6), 0
    for batch in batches(train):
        fold_of = np.array([folds.fold(r["group_id"]) for r in batch], dtype=np.int8)
        values = np.zeros((len(batch), 6))
        for fold in range(3):
            ids = np.flatnonzero(fold_of == fold)
            if len(ids):
                values[ids] = held_out[fold].features(
                    [batch[i]["text"] for i in ids], surnames
                )
        raw[offset : offset + len(batch)] = values
        total += values.sum(axis=0)
        squares += (values * values).sum(axis=0)
        offset += len(batch)
    raw.flush()
    scale = np.maximum(np.sqrt(np.maximum(squares / n - (total / n) ** 2, 0)), 0.05)

    style = StyleVectorizer(roles, full, scale)
    joblib.dump(style, out / "vectorizer.joblib", compress=3)

    log("writing the training matrix")
    cache = out / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    nnz, offset = 0, 0
    with (
        (cache / "data.bin").open("wb") as fd,
        (cache / "indices.bin").open("wb") as fi,
        (cache / "indptr.bin").open("wb") as fp,
        (cache / "labels.bin").open("wb") as fy,
    ):
        np.array([0], np.int32).tofile(fp)
        for batch in batches(train):
            extra = scale_features(raw[offset : offset + len(batch)], scale)
            x = hstack(
                [roles.transform([r["text"] for r in batch]), csr_matrix(extra)],
                format="csr",
            )
            x.data.astype(np.float64, copy=False).tofile(fd)
            x.indices.astype(np.int32).tofile(fi)
            if nnz + x.nnz >= np.iinfo(np.int32).max:
                raise ValueError("training matrix exceeds the int32 index range")
            (x.indptr[1:].astype(np.int64) + nnz).astype(np.int32).tofile(fp)
            np.array([r["pattern_class"] for r in batch], np.int8).tofile(fy)
            nnz += x.nnz
            offset += len(batch)
            if offset % 500000 < len(batch):
                log(f"matrix: {offset:,} rows")
    save(
        cache / "matrix.json",
        {
            "rows": n,
            "features": roles.n_features + 6,
            "nnz": nnz,
            "train_sha256": digest,
        },
    )
    save(
        out / "prepare.json",
        {
            "train_sha256": digest,
            **counts,
            "donor_rows_by_fold_K_C_W": by_fold.tolist(),
            "score_names": NAMES,
            "score_std": scale.tolist(),
            "seconds": round(time.time() - T0, 1),
        },
    )
    log("prepare done")


def load_matrix(cache):
    m = read(cache / "matrix.json")
    x = csr_matrix(
        (
            np.memmap(
                cache / "data.bin", dtype=np.float64, mode="r", shape=(m["nnz"],)
            ),
            np.memmap(
                cache / "indices.bin", dtype=np.int32, mode="r", shape=(m["nnz"],)
            ),
            np.memmap(
                cache / "indptr.bin", dtype=np.int32, mode="r", shape=(m["rows"] + 1,)
            ),
        ),
        shape=(m["rows"], m["features"]),
        copy=False,
    )
    y = np.memmap(cache / "labels.bin", dtype=np.int8, mode="r", shape=(m["rows"],))
    return x, y, m


def fit(args):
    out = args.out
    x, y, meta = load_matrix(out / "cache")
    vectorizer = joblib.load(out / "vectorizer.joblib")
    log(f"fitting LinearSVC on {x.shape[0]:,} x {x.shape[1]:,}, {x.nnz:,} non-zeros")
    model = LinearSVC(**SVM)
    start = time.time()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(x, y)
    if any(issubclass(w.category, ConvergenceWarning) for w in caught):
        raise RuntimeError("LinearSVC did not converge")
    seconds = time.time() - start
    del x, y
    gc.collect()

    ys, pred = [], []
    for batch in batches(args.data / "validation.jsonl"):
        ys.extend(r["pattern_class"] for r in batch)
        pred.extend(
            model.predict(vectorizer.transform([r["text"] for r in batch])).tolist()
        )
    validation = metric(np.array(ys), np.array(pred))
    config = {
        "svm": {k: v for k, v in SVM.items()},
        "features": meta["features"],
        "fit_seconds": round(seconds, 1),
        "iterations": int(model.n_iter_),
    }
    joblib.dump(
        {
            "vectorizer": vectorizer,
            "classifier": model,
            "classes": [0, 1, 2],
            "config": config,
        },
        out / "model.joblib",
        compress=3,
    )
    save(out / "validation.json", {**config, "validation": validation})
    log(
        f"validation macro F1 {validation['macro_f1']:.4f}; model saved to {out / 'model.joblib'}"
    )
    if not args.keep_cache:
        shutil.rmtree(out / "cache")
        (out / "scores.bin").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "step", nargs="?", choices=["prepare", "fit"], help="default: both"
    )
    parser.add_argument(
        "--data", type=Path, default=ROOT / "datasets/korean-name-patterns"
    )
    parser.add_argument(
        "--test-set",
        type=Path,
        default=ROOT / "testsets/shared-test-set/test.jsonl",
        help="names that must not appear in train",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "runs/svm/model")
    parser.add_argument(
        "--keep-cache",
        action="store_true",
        help="keep the training matrix after fitting",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.step in (None, "prepare"):
        prepare(args)
    if args.step in (None, "fit"):
        fit(args)


if __name__ == "__main__":
    main()
