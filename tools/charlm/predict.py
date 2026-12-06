"""Classify names with a trained model (results/charlm/model.pkl, produced by `run_experiment.py final`).

python tools/charlm/predict.py "Isaac Jang" "Jihoon Kim" "Wei Zhang"
python tools/charlm/predict.py --words "Vladimir Park"     # also show the per-word scores
"""

import argparse
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from charlm.normalize import normalize  # noqa: E402

CLASSES = ["0 non-Korean", "1 Korean", "2 Western given + Korean surname"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--model", type=Path, default=ROOT / "results/charlm/model.pkl")
    ap.add_argument(
        "--words",
        action="store_true",
        help="print per-word scores (positive = Korean-like word)",
    )
    a = ap.parse_args()
    clf = pickle.load(open(a.model, "rb"))
    prob = clf.predict_proba(a.names)
    scores = (
        clf.words.word_scores([normalize(x) for x in a.names])
        if a.words and clf.words
        else None
    )
    for i, (name, p) in enumerate(zip(a.names, prob)):
        line = f"{name:28s} P(0)={p[0]:.3f}  P(1)={p[1]:.3f}  P(2)={p[2]:.3f}  ->  {CLASSES[p.argmax()]}"
        if scores is not None:
            line += "   words: " + " ".join(
                f"{w}({s:+.1f})" for w, s in zip(normalize(name).split(), scores[i])
            )
        print(line)
