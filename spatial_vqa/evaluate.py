import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path

from .predict import add_model_options, answer, load_predictor


def read_manifest(path):
    with path.open(encoding="utf-8") as source:
        records = [json.loads(line) for line in source if line.strip()]
    ids = set()
    for row in records:
        for key in ("qid", "image_id", "image_path", "question", "answer"):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f"Each manifest row needs a nonempty {key}")
        if row["qid"] in ids or type(row.get("is_spatial")) is not bool:
            raise ValueError(f"Invalid or duplicate record: {row['qid']}")
        ids.add(row["qid"])
    if not records:
        raise ValueError("The manifest is empty")
    return records


def file_hash(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def fingerprint(args):
    if args.ollama:
        from .ollama import OllamaPredictor
        return {args.ollama: OllamaPredictor.digests[args.ollama]}
    directory = args.model_dir.resolve(strict=True)
    files = sorted(p for p in directory.iterdir() if p.suffix in (".json", ".safetensors"))
    if not any(p.suffix == ".safetensors" for p in files):
        raise ValueError("A trained package must contain safetensors")
    return {p.name: file_hash(p) for p in files}


def bind_database(db, run_identity):
    identity = json.dumps(run_identity, sort_keys=True)
    with db:
        db.execute("CREATE TABLE IF NOT EXISTS protocol (key INTEGER PRIMARY KEY CHECK(key=1), identity TEXT NOT NULL)")
        db.execute("CREATE TABLE IF NOT EXISTS predictions (idx INTEGER PRIMARY KEY, qid TEXT UNIQUE NOT NULL, image_sha TEXT NOT NULL, prediction TEXT NOT NULL, valid INTEGER NOT NULL)")
        db.execute("INSERT OR IGNORE INTO protocol VALUES (1, ?)", (identity,))
        if db.execute("SELECT identity FROM protocol WHERE key=1").fetchone() != (identity,):
            raise ValueError("Output belongs to a different manifest, model, or protocol")


def image_path(root, relative):
    candidate = Path(relative)
    if candidate.is_absolute():
        raise ValueError("Manifest image_path must be relative to --images")
    resolved = (root / candidate).resolve(strict=True)
    if not resolved.is_relative_to(root):
        raise ValueError(f"Image outside dataset root: {relative}")
    return resolved


def grade(prediction, reference, binary):
    text, valid = prediction
    if not isinstance(text, str) or type(valid) is not bool:
        raise ValueError("Predictions require a string prediction and a boolean valid flag")
    text = text.strip()
    if binary:
        text = text.casefold()
        if reference not in ("yes", "no"):
            raise ValueError("What'sUp requires binary ground truth")
        valid = valid and text in ("yes", "no")
    return int(valid and text == reference), valid


def score(records, predictions, dataset, label="answer"):
    if label not in {"answer", "original_official_answer"}:
        raise ValueError("Unsupported label field")
    if set(predictions) != {r["qid"] for r in records}:
        raise ValueError("Prediction IDs must match the manifest exactly")
    binary = dataset == "whatsup"
    hits = spatial = spatial_hits = invalid = 0
    class_n, class_hits = Counter(), Counter()
    image_hits, quartet_hits = defaultdict(list), defaultdict(list)
    for row in records:
        gold = row[label]
        correct, valid = grade(predictions[row["qid"]], gold, binary)
        hits += correct
        invalid += not valid
        spatial += row["is_spatial"]
        spatial_hits += correct * row["is_spatial"]
        if binary:
            class_n[gold] += 1
            class_hits[gold] += correct
            image_hits[row["image_id"]].append(correct)
            quartet_hits[row["quartet_id"]].append(correct)
    n = len(records)
    result = dict(questions=n, correct=hits, accuracy=hits/n, invalid=invalid,
                  spatial_questions=spatial, spatial_correct=spatial_hits,
                  spatial_accuracy=spatial_hits/spatial if spatial else None)
    if binary:
        if not all(class_n[k] for k in ("yes", "no")):
            raise ValueError("Balanced accuracy requires both answer classes")
        recalls = {k: class_hits[k]/class_n[k] for k in ("yes", "no")}
        result.update(balanced_accuracy=sum(recalls.values())/2, class_recall=recalls,
                      all_per_image=sum(map(all, image_hits.values()))/len(image_hits),
                      all_per_quartet=sum(map(all, quartet_hits.values()))/len(quartet_hits))
    return result


def run(args):
    records = read_manifest(args.manifest)
    root = args.images.resolve(strict=True)
    args.database.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.database, timeout=900)
    try:
        bind_database(db, dict(version=1, dataset=args.dataset, manifest=file_hash(args.manifest), model=fingerprint(args)))
        hashes = {}
        predictor = None
        for idx, row in enumerate(records):
            image = image_path(root, row["image_path"])
            if image not in hashes:
                hashes[image] = file_hash(image)
            sha = hashes[image]
            if row.get("image_sha256", sha) != sha:
                raise ValueError(f"Image differs from manifest: {row['qid']}")
            with db:
                db.execute("BEGIN IMMEDIATE")
                previous = db.execute("SELECT qid,image_sha FROM predictions WHERE idx=?", (idx,)).fetchone()
                if previous:
                    if previous != (row["qid"], sha):
                        raise ValueError(f"Committed input changed: {row['qid']}")
                    continue
                if predictor is None:
                    predictor = load_predictor(args)
                response, valid = answer(predictor, image, row["question"], binary=args.dataset == "whatsup")
                db.execute("INSERT INTO predictions VALUES (?, ?, ?, ?, ?)", (idx, row["qid"], sha, response, int(valid)))
        predictions = {qid: (value, bool(valid)) for qid, value, valid in db.execute("SELECT qid,prediction,valid FROM predictions")}
        return score(records, predictions, args.dataset)
    finally:
        db.close()


def external_predictions(path, manifest=None, dataset=None):
    if path.suffix in (".sqlite", ".db"):
        uri = path.resolve(strict=True).as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True)
        try:
            if manifest is not None:
                identity = json.loads(db.execute("SELECT identity FROM protocol WHERE key=1").fetchone()[0])
                if identity.get("manifest") != file_hash(manifest) or identity.get("dataset") != dataset:
                    raise ValueError("Predictions were produced for a different manifest or dataset")
            return {qid: (value, bool(valid)) for qid, value, valid in db.execute("SELECT qid,prediction,valid FROM predictions")}
        finally:
            db.close()
    result = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["qid"] in result:
                raise ValueError(f"Duplicate prediction: {row['qid']}")
            result[row["qid"]] = (row["prediction"], row["valid"])
    return result


def main():
    parser = argparse.ArgumentParser(description="Evaluate local weights on a question manifest.")
    sub = parser.add_subparsers(dest="command", required=True)
    runner = sub.add_parser("run")
    add_model_options(runner, allow_ollama=True)
    runner.add_argument("--images", type=Path, required=True)
    runner.add_argument("--database", type=Path, required=True)
    scorer = sub.add_parser("score")
    scorer.add_argument("--predictions", type=Path, required=True)
    scorer.add_argument("--label", choices=("answer", "original_official_answer"), default="answer")
    for command in (runner, scorer):
        command.add_argument("--manifest", type=Path, required=True)
        command.add_argument("--dataset", choices=("gqa", "whatsup"), required=True)
    args = parser.parse_args()
    result = run(args) if args.command == "run" else score(
        read_manifest(args.manifest), external_predictions(args.predictions, args.manifest, args.dataset), args.dataset, args.label
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
