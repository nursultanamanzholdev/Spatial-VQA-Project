import argparse
import csv
import json
from pathlib import Path

import numpy as np


def compare(path, first, second, spatial_only=False):
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source)
        fields = set(reader.fieldnames or ())
        if not {first, second, "qid", "image_id", "is_spatial"} <= fields:
            raise ValueError("The ledger must include both models and question identifiers")
        rows = [row for row in reader if not spatial_only or row["is_spatial"] == "1"]
    if not rows or len({r["qid"] for r in rows}) != len(rows):
        raise ValueError("Expected a nonempty ledger with unique question IDs")
    for row in rows:
        if any(row[model] not in ("0", "1") for model in (first, second)):
            raise ValueError("Model columns must contain binary correctness indicators")
    binary = "positive_class" in fields
    cluster = "quartet_id" if binary else "image_id"
    groups = sorted({row[cluster] for row in rows})
    indexes = {g: i for i, g in enumerate(groups)}
    labels = sorted({r["subset"] for r in rows}) if binary else [None]
    strata = {r[cluster]: r["subset"] for r in rows} if binary else {}
    if binary and any(strata[r[cluster]] != r["subset"] or r["positive_class"] not in ("0", "1") for r in rows):
        raise ValueError("Invalid quartet membership or class")
    den = np.zeros((len(groups), 2 if binary else 1), dtype=np.int64)
    delta = np.zeros_like(den)
    for row in rows:
        ix = indexes[row[cluster]]
        category = int(row["positive_class"]) if binary else 0
        den[ix, category] += 1
        delta[ix, category] += int(row[first]) - int(row[second])
    rng = np.random.default_rng(17)
    weights = np.zeros((2000, len(groups)), dtype=np.int64)
    for stratum in labels:
        cols = [i for i,g in enumerate(groups) if not binary or strata[g] == stratum]
        weights[:,cols] = rng.multinomial(len(cols), [1/len(cols)]*len(cols), size=2000)
    denom = weights @ den
    if np.any(denom == 0):
        raise ValueError("Resampled data lack one of the required classes")
    samples = (100*(weights @ delta)/denom).mean(axis=1)
    value = (100*delta.sum(axis=0)/den.sum(axis=0)).mean()
    return dict(first=first, second=second, questions=len(rows), clusters=len(groups),
                metric="balanced_accuracy" if binary else "exact_match",
                difference_percentage_points=float(value), ci95_percentage_points=np.percentile(samples, [2.5,97.5]).tolist(),
                resamples=2000, seed=17)


def main():
    parser = argparse.ArgumentParser(description="Paired comparison of question-level correctness.")
    parser.add_argument("ledger", type=Path)
    parser.add_argument("first")
    parser.add_argument("second")
    parser.add_argument("--spatial-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare(args.ledger, args.first, args.second, args.spatial_only), indent=2))


if __name__ == "__main__":
    main()
