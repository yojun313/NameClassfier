"""Classify names with a trained SVM.

    uv run --group svm python tools/svm/predict.py "David Kim" "Kim Minsoo" "Wei Zhang"
    uv run --group svm python tools/svm/predict.py --file names.txt

The default model is results/svm/model/model.joblib, or the model.joblib next to this file in a
clone of the Hub repo. The numbers printed are raw SVM margins, one per class; the largest wins. They are not probabilities.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HUB_CLONE = (HERE / "svm").is_dir()  # the package sits next to this file on the Hub
ROOT = HERE if HUB_CLONE else HERE.parents[1]
sys.path.insert(0, str(ROOT if HUB_CLONE else ROOT / "src"))
MODEL = ROOT / ("model.joblib" if HUB_CLONE else "results/svm/model/model.joblib")
import svm  # noqa: E402


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("names", nargs="*")
    parser.add_argument("--file", type=Path, help="one name per line")
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    names = list(args.names)
    if args.file:
        names += [
            s.strip()
            for s in args.file.read_text(encoding="utf-8").splitlines()
            if s.strip()
        ]
    if not names:
        parser.error("give names or --file")
    if not args.model.exists():
        sys.exit(
            f"{args.model} not found; train one with tools/svm/train.py or pass --model"
        )

    bundle = svm.load(args.model)
    margins = svm.margins(bundle, names)
    width = max(len(n) for n in names)
    print(
        f"{'name':<{width}}  class  {'margin 0':>8} {'margin 1':>8} {'margin 2':>8}  label"
    )
    for name, m in zip(names, margins):
        cls = int(m.argmax())
        print(
            f"{name:<{width}}  {cls:>5}  {m[0]:8.3f} {m[1]:8.3f} {m[2]:8.3f}  {svm.LABELS[cls]}"
        )


if __name__ == "__main__":
    main()
