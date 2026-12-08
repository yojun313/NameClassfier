"""Name normalization, dataset reading and metrics shared by the SVM scripts."""

import json
import unicodedata

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score

CLASS_NAMES = ["non_korean", "korean", "mixed"]


def normalize(text):
    """NFKC, case-fold and collapse whitespace. Rejects empty names."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Name must be a non-empty string")
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def surname_key(token):
    """Letters only, without accents: 'Gwak-' and 'gwák' both become 'gwak'."""
    token = "".join(
        c
        for c in unicodedata.normalize("NFKD", token.casefold())
        if not unicodedata.combining(c)
    )
    return "".join(c for c in token if c.isalpha())


def batches(path, size=10000):
    """Yield lists of dataset rows. Every row needs a non-empty `text` and a class 0-2."""
    batch = []
    with open(path, "rb") as stream:
        for line in stream:
            row = json.loads(line)
            if type(row["pattern_class"]) is not int or row["pattern_class"] not in (
                0,
                1,
                2,
            ):
                raise ValueError(f"{path}: invalid pattern_class")
            normalize(row["text"])
            batch.append(row)
            if len(batch) == size:
                yield batch
                batch = []
    if batch:
        yield batch


def metric(y, pred):
    """Three-class accuracy, F1, confusion matrix and per-class report."""
    kw = dict(labels=[0, 1, 2], zero_division=0)
    return {
        "n": len(y),
        "accuracy": float(np.mean(y == pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", **kw)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", **kw)),
        "confusion_matrix": confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        "classification_report": classification_report(
            y, pred, target_names=CLASS_NAMES, output_dict=True, **kw
        ),
    }


def binary(y_true, y_pred):
    """Precision, recall and F1 of 0/1 decisions."""
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {
        "n": len(y_true),
        "precision": p,
        "recall": r,
        "f1": 2 * p * r / (p + r) if p + r else 0.0,
        "accuracy": (tp + tn) / len(y_true),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
