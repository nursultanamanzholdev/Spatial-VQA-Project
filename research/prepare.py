import argparse
import hashlib
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import sqlite3
import tempfile

import ijson
from PIL import Image

from .io import digest_file, fresh_output, json_line
from .annotations import SCENE_SHA256, SPECS, grounding_rows, normalized_box, spatial_tags


PROTOCOL = Path(__file__).with_name("protocol")
SUBSETS = {
    "A": ("controlled_images", ("left", "right", "on", "under"), 412, "77ee94ae35552ed643ecd47f700daa178e10051458baae99d5c4c5d5922590d3"),
    "B": ("controlled_clevr", ("left", "right", "front", "behind"), 408, "2c0df1ab59d13d71442752b4b3c7353114d712a785b0850ec22e11c2b0c474c9"),
}
OPPOSITES = {"left": "right", "right": "left", "on": "under", "under": "on", "front": "behind", "behind": "front"}
PHRASES = {"left": "to the left of", "right": "to the right of", "front": "in front of", "behind": "behind", "on": "on", "under": "under"}
RELATIONS = {phrase: relation for relation, phrase in PHRASES.items()}
CAPTION = re.compile(r"^A (.+?) (to the left of|to the right of|in front of|behind|under|on) a (.+)$")
PLURAL = {"glasses", "headphones", "scissors", "shoes", "sunglasses"}
PILLOW = {
    "controlled_images/pillow_left_of_chair.jpeg": ("right", "78e8f4e54bff0d54266eb893c41c34e42a2a074e2c8df9ad0d1c5193bc0fe7d5"),
    "controlled_images/pillow_right_of_chair.jpeg": ("left", "22b1213f92f2de7e407cab984ea20e8139b92a06dbeeb95800f8971861098b31"),
}


def graph_index(path, db):
    if digest_file(path) != SCENE_SHA256:
        raise ValueError("Unexpected GQA training scene graph release")
    db.execute("CREATE TABLE graphs (id TEXT PRIMARY KEY, data TEXT)")
    with path.open("rb") as stream:
        for iid, graph in ijson.kvitems(stream, ""):
            graph_data = {"width": graph["width"], "height": graph["height"],
                          "boxes": {str(oid): normalized_box(graph, obj) for oid, obj in graph["objects"].items()}}
            db.execute("INSERT INTO graphs VALUES (?, ?)", (iid, json_line(graph_data)))
    db.commit()


def gqa(args):
    spec = SPECS[args.split]
    source = args.questions / spec["filename"]
    if digest_file(source) != spec["source_sha256"]:
        raise ValueError(f"Unexpected GQA {args.split} question release")
    if args.split == "train" and args.scene_graphs is None:
        raise ValueError("Training preparation requires --scene-graphs")
    vocabulary = set(json.loads((PROTOCOL / "answers.json").read_text()))
    selected = set((PROTOCOL / "qwen25k.txt").read_text().splitlines())
    image_paths = {}
    duplicates = set()
    for path in args.images.rglob("*.jpg"):
        if path.stem in image_paths:
            duplicates.add(path.stem)
        else:
            image_paths[path.stem] = path.relative_to(args.images).as_posix()
    total = spatial = unseen = qwen_boxes = 0
    images = set()
    with tempfile.TemporaryDirectory() as stage, sqlite3.connect(Path(stage) / "rows.db") as db:
        db.execute("CREATE TABLE records (id TEXT PRIMARY KEY, data TEXT)")
        if args.split == "train":
            graph_index(args.scene_graphs, db)

        @lru_cache(maxsize=2048)
        def graph_for(iid):
            record = db.execute("SELECT data FROM graphs WHERE id=?", (iid,)).fetchone()
            if record is None:
                raise ValueError(f"Missing scene graph for {iid}")
            return json.loads(record[0])

        @lru_cache(maxsize=25000)
        def image_size(iid):
            with Image.open(args.images / image_paths[iid]) as image:
                return image.size

        with source.open("rb") as stream:
            for qid, source_row in ijson.kvitems(stream, ""):
                iid = str(source_row["imageId"])
                if iid in duplicates or iid not in image_paths:
                    raise ValueError(f"Missing or ambiguous image file for {iid}")
                tags = sorted(spatial_tags(source_row))
                row = dict(qid=qid, image_id=iid, image_path=image_paths[iid], question=source_row["question"],
                           answer=source_row["answer"], is_spatial=bool(tags), tags=tags,
                           known_answer=source_row["answer"] in vocabulary)
                if args.split == "train":
                    annotations = source_row.get("annotations", {}).get("question", {})
                    graph = graph_for(iid)
                    row["mentions"] = [{"span": span, "box": graph["boxes"][str(oid)]} for span, oid in annotations.items()
                                       if graph["boxes"].get(str(oid)) is not None]
                    if qid in selected:
                        geometry = image_size(iid) == (graph["width"], graph["height"])
                        auxiliary, _ = grounding_rows(dict(row, question_annotations=annotations),
                                                      dict(graph, geometry_valid=geometry))
                        if auxiliary:
                            row["grounding"] = {key: auxiliary[0][key] for key in ("prompt", "completion")}
                            qwen_boxes += 1
                db.execute("INSERT INTO records VALUES (?, ?)", (qid, json_line(row)))
                images.add(iid)
                total += 1
                spatial += bool(tags)
                unseen += not row["known_answer"]
        if (total, len(images)) != (spec["questions"], spec["images"]):
            raise ValueError("GQA release population changed")
        if args.split == "train" and qwen_boxes != 20318:
            raise ValueError(f"Expected 20,318 eligible auxiliary tasks, found {qwen_boxes}")
        if args.split != "train" and (spatial, unseen) != (spec["spatial_questions"], spec["unknown_answers"]):
            raise ValueError("Spatial or out-of-vocabulary population changed")
        population = hashlib.sha256()
        image_hash = hashlib.sha256("".join(iid + "\n" for iid in sorted(images)).encode()).hexdigest()
        if image_hash != spec["image_ids_sha256"]:
            raise ValueError("GQA image IDs changed")
        with fresh_output(args.output) as output:
            for qid, line in db.execute("SELECT id, data FROM records ORDER BY id COLLATE BINARY"):
                population.update((qid + "\n").encode())
                output.write(line)
            if population.hexdigest() != spec["question_ids_sha256"]:
                raise ValueError("GQA question IDs or row order changed")
    return {"split": args.split, "questions": total, "images": len(images), "spatial": spatial,
            "out_of_vocabulary": unseen, "qwen_auxiliary": qwen_boxes}


def whatsup(args):
    counts = Counter()
    labels = Counter()
    quartets = set()
    with fresh_output(args.output) as output:
        for subset, (directory, relations, size, sha) in SUBSETS.items():
            source = args.annotations / f"{directory}_dataset.json"
            if digest_file(source) != sha:
                raise ValueError(f"Unexpected What'sUp subset {subset}")
            examples = []
            members = defaultdict(list)
            for item in json.loads(source.read_text()):
                path = Path(item["image_path"])
                if path.parts[:2] != ("data", directory) or len(path.parts) != 3:
                    raise ValueError(f"Invalid What'sUp image path {path}")
                relative = path.relative_to("data").as_posix()
                if not (args.images / relative).is_file():
                    raise FileNotFoundError(relative)
                captions = [CAPTION.fullmatch(caption) for caption in item["caption_options"]]
                if len(captions) != 4 or not all(captions):
                    raise ValueError(f"Invalid What'sUp captions for {relative}")
                subject, phrase, reference = captions[0].groups()
                official = RELATIONS[phrase]
                decoded = [(match[1], RELATIONS[match[2]], match[3]) for match in captions]
                if {(s, r) for s, _, r in decoded} != {(subject, reference)} or Counter(x[1] for x in decoded) != Counter(relations):
                    raise ValueError(f"Invalid caption set for {relative}")
                members[subject, reference].append(official)
                examples.append((relative, subject, reference, official))
            if len(examples) != size or any(Counter(m) != Counter(relations) for m in members.values()):
                raise ValueError("Incomplete What'sUp quartets")
            groups = {pair: f"whatsup_{subset}_g{i:03d}" for i, pair in enumerate(sorted(members), 1)}
            for index, (relative, subject, reference, official) in enumerate(sorted(examples), 1):
                image_id = f"whatsup_{subset}_i{index:04d}"
                gold = official
                if relative in PILLOW:
                    gold, expected = PILLOW[relative]
                    if digest_file(args.images / relative) != expected:
                        raise ValueError(f"Image for label correction changed: {relative}")
                group = groups[subject, reference]
                quartets.add(group)
                for offset, relation in enumerate(relations):
                    if args.mode == "same-axis" and relation not in (gold, OPPOSITES[gold]):
                        continue
                    verb = "Are" if subject in PLURAL else "Is"
                    question = f"{verb} the {subject} {PHRASES[relation]} the {reference}?"
                    qid = f"{image_id}_c{offset}"
                    official_answer = "yes" if relation == official else "no"
                    audited = "yes" if relation == gold else "no"
                    answer = official_answer
                    if args.mode == "same-axis":
                        question = question.replace("banjo", "stringed instrument")
                        if relation in {"left", "right", "front", "behind"}:
                            question = "From the camera's viewpoint, " + question[0].lower() + question[1:]
                        if relation == "on":
                            question = question.replace(" on the ", " resting on and supported by the ")
                        qid = "v2_" + qid
                        answer = audited
                    row = dict(qid=qid, image_id=image_id, image_path=relative, question=question,
                               answer=answer, is_spatial=True, known_answer=True, subset=subset,
                               quartet_id=group, group_id=group, relation=relation,
                               original_official_answer=official_answer, audited_answer=audited)
                    output.write(json_line(row))
                    labels[answer] += 1
                counts[subset] += 1
        expected_no = 820 if args.mode == "same-axis" else 2460
        if counts != {"A": 412, "B": 408} or len(quartets) != 205 or labels != {"yes": 820, "no": expected_no}:
            raise ValueError("What'sUp population mismatch")
    return dict(images=sum(counts.values()), quartets=len(quartets), labels=dict(labels))


def main():
    parser = argparse.ArgumentParser()
    tasks = parser.add_subparsers(required=True)
    first = tasks.add_parser("gqa")
    first.add_argument("--split", choices=SPECS, required=True)
    first.add_argument("--questions", type=Path, required=True)
    first.add_argument("--scene-graphs", type=Path)
    first.set_defaults(action=gqa)
    second = tasks.add_parser("whatsup")
    second.add_argument("--annotations", type=Path, required=True)
    second.add_argument("--mode", choices=("same-axis", "all-relations"), default="same-axis")
    second.set_defaults(action=whatsup)
    for p in (first, second):
        p.add_argument("--images", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(args.action(args), indent=2))


if __name__ == "__main__":
    main()
