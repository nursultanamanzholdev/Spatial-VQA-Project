import argparse
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .evaluate import external_predictions, grade, read_manifest


def main():
    parser = argparse.ArgumentParser(description="Align multiple prediction sets by question ID.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", choices=("gqa", "whatsup"), required=True)
    parser.add_argument("--model", nargs=2, action="append", metavar=("NAME", "PREDICTIONS"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = read_manifest(args.manifest)
    ids = {r["qid"] for r in records}
    binary = args.dataset == "whatsup"
    fields = ["qid", "image_id", "is_spatial"]
    if binary:
        fields += ["quartet_id", "subset", "positive_class"]
    systems = {}
    for name, path in args.model:
        if name in fields or name in systems:
            raise ValueError(f"Duplicate or reserved name: {name}")
        predictions = external_predictions(Path(path), args.manifest, args.dataset)
        if set(predictions) != ids:
            raise ValueError(f"{name} and the manifest have different question IDs")
        systems[name] = predictions
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=args.output.parent, delete=False) as sink:
        temporary = Path(sink.name)
        try:
            writer = csv.DictWriter(sink, fields+list(systems), lineterminator="\n")
            writer.writeheader()
            for row in records:
                values = dict(qid=row["qid"], image_id=row["image_id"], is_spatial=int(row["is_spatial"]))
                if binary:
                    values.update(quartet_id=row["quartet_id"], subset=row["subset"], positive_class=int(row["answer"]=="yes"))
                for name,predictions in systems.items():
                    values[name], _ = grade(predictions[row["qid"]], row["answer"], binary)
                writer.writerow(values)
            sink.flush()
            os.fsync(sink.fileno())
            os.replace(temporary, args.output)
        finally:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
