"""Load a trained SVM bundle and classify names."""

import sys
import types

import joblib
import numpy as np

from . import profiles, roles
from .text import normalize

LABELS = ["non-Korean", "Korean", "Western given + Korean surname"]

# Module paths used when the released model was first trained, so that its pickle still loads.
LEGACY_MODULES = {
    "others.svm_kr3_roles.features": roles,
    "others.svm_style_profiles.features": profiles,
}


def load(path):
    """Read a model.joblib written by tools/svm/train.py (or by the original experiment)."""
    for name, module in LEGACY_MODULES.items():
        parts = name.split(".")
        for i in range(1, len(parts)):
            sys.modules.setdefault(
                ".".join(parts[:i]), types.ModuleType(".".join(parts[:i]))
            )
        sys.modules.setdefault(name, module)
    bundle = joblib.load(path)
    if not {"vectorizer", "classifier"} <= set(bundle):
        raise ValueError(f"{path} is not an SVM model bundle")
    return bundle


def margins(bundle, names, batch_size=5000):
    """Raw one-vs-rest SVM margins, shape (len(names), 3). These are not probabilities."""
    out = []
    for start in range(0, len(names), batch_size):
        part = names[start : start + batch_size]
        x = bundle["vectorizer"].transform([normalize(n) for n in part])
        out.append(bundle["classifier"].decision_function(x))
    return np.vstack(out) if out else np.zeros((0, 3))


def predict(bundle, names):
    """Class with the largest margin for every name."""
    return bundle["classifier"].classes_[margins(bundle, names).argmax(axis=1)]
