"""Compare two classifiers and save the better one.

Evaluation is leave-one-person-out, so no person is in both train and test.
With only one person that is impossible: the default then saves logistic
regression without a score. --within-person instead compares the models by
holding out whole bursts of that one person (an optimistic estimate).
"""

import argparse
import sys

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from config import ROOT, load_emotes
from features import FEATURE_SIZE

# Logistic regression is first, so it wins ties.
MODELS = {
    "logistic regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000)),
    "small MLP": lambda: make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64,), alpha=0.01, max_iter=500,
                      random_state=0)),
}


def load_data(folder, labels):
    """Return x, y, person, burst, or None if there is nothing usable."""
    parts = []
    for path in sorted(folder.glob("*.npz")):
        try:
            with np.load(path) as data:
                if data["x"].shape[1:] != (FEATURE_SIZE,):
                    raise ValueError("old feature format, record it again")
                keep = np.isin(data["y"], labels)  # drop removed classes
                parts.append([data[k][keep] for k in ("x", "y", "person", "burst")])
        except Exception as err:
            print(f"Skipping {path.name}: {err}", file=sys.stderr)
    if not parts:
        return None
    return [np.concatenate(column) for column in zip(*parts)]


def person_folds(person):
    """One boolean test mask per person."""
    return [person == name for name in np.unique(person)]


def burst_folds(y, burst):
    """Up to 4 test masks of whole bursts, spread over every class."""
    ids = {c: list(dict.fromkeys(burst[y == c])) for c in np.unique(y)}
    k = min(4, min(len(v) for v in ids.values()))
    if k < 2:
        return []
    return [np.isin(burst, [b for v in ids.values() for b in v[i::k]])
            for i in range(k)]


def evaluate(make_model, x, y, folds):
    """Pool the test predictions of all folds. Returns (true, predicted)."""
    true, predicted = [], []
    for test in folds:
        if len(np.unique(y[~test])) < 2:
            raise ValueError("a training fold has fewer than two classes")
        model = make_model().fit(x[~test], y[~test])
        true.extend(y[test])
        predicted.extend(model.predict(x[test]))
    return np.array(true), np.array(predicted)


def report(name, true, predicted, labels):
    score = f1_score(true, predicted, labels=labels, average="macro", zero_division=0)
    matrix = confusion_matrix(true, predicted, labels=labels)
    width = max(len(c) for c in labels)
    print(f"\n{name}: macro-F1 {score:.3f}")
    print("rows = true, columns = predicted (numbered like the rows)")
    print(" " * (width + 4) + "".join(f"{i:>6}" for i in range(1, len(labels) + 1)))
    for i, (label, row) in enumerate(zip(labels, matrix), 1):
        print(f"{i:>2} {label:<{width}} " + "".join(f"{n:>6}" for n in row))
    return score


def main(argv=None, root=ROOT) -> int:
    parser = argparse.ArgumentParser(description="Train the emote classifier.")
    parser.add_argument("--within-person", action="store_true",
                        help="with one person, compare models on held-out bursts")
    args = parser.parse_args(argv)
    labels = [e.label for e in load_emotes()]
    data = load_data(root / "data", labels)
    if data is None:
        print("No data. Run collect.py first.", file=sys.stderr)
        return 1
    x, y, person, burst = data
    present = [c for c in labels if c in y]
    if len(present) < 2:
        print("Record at least two classes.", file=sys.stderr)
        return 1
    if len(present) < len(labels):
        print("No samples for:", ", ".join(c for c in labels if c not in y))

    folds = []
    if len(np.unique(person)) >= 2:
        print(f"Leave-one-person-out over {len(np.unique(person))} people.")
        folds = person_folds(person)
    elif args.within_person:
        print("ONE PERSON: holding out whole bursts. This is NOT leave-one-person-"
              "out and likely overstates live accuracy.")
        folds = burst_folds(y, burst)
        if not folds:
            print("Record at least two bursts of every class.", file=sys.stderr)
            return 1
    else:
        print("Only one person, so leave-one-person-out is impossible. Saving "
              "logistic regression without a score.\nTo compare models on held-out "
              "bursts, run: python train.py --within-person")

    best = next(iter(MODELS))
    if folds:
        try:
            scores = {name: report(name, *evaluate(make, x, y, folds), present)
                      for name, make in MODELS.items()}
        except ValueError as err:
            print(f"Cannot evaluate: {err}", file=sys.stderr)
            return 1
        best = max(scores, key=scores.get)

    (root / "models").mkdir(exist_ok=True)
    joblib.dump(MODELS[best]().fit(x, y), root / "models" / "classifier.joblib")
    print(f"\nSaved {best}, trained on all data, to models/classifier.joblib")
    return 0


if __name__ == "__main__":
    sys.exit(main())
