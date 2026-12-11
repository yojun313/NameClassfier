"""Classify names with the trained character n-gram LM.

In the repository the default model is results/charlm/model/model.pkl (see `run_experiment.py final`);
in a clone of the Hub repo it is the model.pkl next to this file.

python tools/charlm/predict.py "Isaac Jang" "Jihoon Kim" "Wei Zhang"
python tools/charlm/predict.py --words "Vladimir Park"     # also show the per-word scores
"""

import argparse
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HUB_CLONE = (HERE / "charlm").is_dir()  # the package sits next to this file on the Hub
ROOT = HERE if HUB_CLONE else HERE.parents[1]
sys.path.insert(0, str(ROOT if HUB_CLONE else ROOT / "src"))
MODEL = ROOT / ("model.pkl" if HUB_CLONE else "results/charlm/model/model.pkl")
from charlm.normalize import normalize  # noqa: E402

CLASSES = ["0 non-Korean", "1 Korean", "2 Western given + Korean surname"]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--model", type=Path, default=MODEL)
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
