import argparse
import json
import math
from pathlib import Path
import random
import tempfile

import numpy as np

from .annotations import QA_PROMPT
from .prepare import PROTOCOL
from .io import digest_file, run_lock
from .qwen_objective import configure_language_checkpointing, loss, prepare_example


def load_rows(path, ids):
    rows = {}
    wanted = set(ids)
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["qid"] in wanted:
                if row["qid"] in rows:
                    raise ValueError("Duplicate training row")
                rows[row["qid"]] = row
    if set(rows) != wanted:
        raise ValueError("Prepared questions and saved order differ")
    return [rows[qid] for qid in ids]


def save_state(destination, model, optimizer, progress, identity):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as stage:
        draft = Path(stage) / "complete"
        draft.mkdir()
        values = dict(tree_flatten(model.trainable_parameters()))
        opt_values = dict(tree_flatten(optimizer.state))
        mx.eval(values, opt_values)
        mx.save_safetensors(str(draft / "adapters.safetensors"), values)
        mx.save_safetensors(str(draft / "optimizer.safetensors"), opt_values)
        rng = {str(i): np.array(k) for i, k in enumerate(mx.random.state)}
        np.savez(draft / "mlx_rng.npz", **rng)
        host = np.random.get_state()
        state = {"identity": identity, "progress": progress, "python_rng": random.getstate(),
                 "numpy_rng": [host[0], host[1].tolist(), int(host[2]), int(host[3]), float(host[4])],
                 "files": {f.name: digest_file(f) for f in draft.iterdir()}}
        (draft / "state.json").write_text(json.dumps(state, indent=2) + "\n")
        draft.rename(destination)


def tuples(value):
    return tuple(tuples(item) for item in value) if isinstance(value, list) else value


def restore_state(directory, model, optimizer, identity=None):
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    state = json.loads((directory / "state.json").read_text())
    if identity is not None and identity != state["identity"]:
        raise ValueError("Training identity differs")
    for name, digest in state["files"].items():
        if digest_file(directory / name) != digest:
            raise ValueError(f"Invalid checkpoint file {name}")
    for name, tree in [("adapters", model.trainable_parameters()), ("optimizer", optimizer.state)]:
        current = dict(tree_flatten(tree))
        values = mx.load(str(directory / (name + ".safetensors")))
        if set(values) != set(current) or any(values[k].shape != v.shape or values[k].dtype != v.dtype
                                               for k, v in current.items()):
            raise ValueError(f"Invalid {name} tensors")
        loaded = tree_unflatten(list(values.items()))
        if name == "adapters":
            model.update(loaded)
        else:
            optimizer.state = loaded
    with np.load(directory / "mlx_rng.npz", allow_pickle=False) as saved:
        if len(saved.files) != len(mx.random.state):
            raise ValueError("MLX RNG state shape changed")
        for i, current in enumerate(mx.random.state):
            key = mx.array(saved[str(i)])
            if key.shape != current.shape or key.dtype != current.dtype:
                raise ValueError("Incompatible RNG key")
            mx.random.state[i][:] = key
    random.setstate(tuples(state["python_rng"]))
    generator, keys, position, gauss, cached = state["numpy_rng"]
    np.random.set_state((generator, np.asarray(keys, dtype=np.uint32), position, gauss, cached))
    mx.eval(model.trainable_parameters(), optimizer.state, list(mx.random.state))
    return state["progress"]


def build(base):
    import mlx.core as mx
    import mlx.optimizers as optim
    from spatial_vqa.qwen.runtime import build_model

    mx.set_default_device(mx.gpu)
    mx.set_memory_limit(30 * 1024**3)
    mx.set_cache_limit(512 * 1024**2)
    model, processor = build_model(base, seed=17)
    configure_language_checkpointing(model.language_model.model.layers, enabled=True, threshold=768)
    model.train()
    model.vision_tower.eval()
    optimizer = optim.AdamW(learning_rate=1e-6, betas=(.9, .999), eps=1e-8, weight_decay=.01)
    optimizer.init(model.trainable_parameters())
    mx.eval(model.trainable_parameters(), optimizer.state)
    return model, processor, optimizer


def tasks(row, images, grounded):
    image = images / row["image_path"]
    yield image, QA_PROMPT.format(question=row["question"]), row["answer"], "qa"
    if grounded and row.get("grounding"):
        aux = row["grounding"]
        yield image, aux["prompt"], aux["completion"], "grounding"


def validate(model, processor, rows, images):
    model.eval()
    total = 0.
    for row in rows:
        image, prompt, target, task = next(tasks(row, images, False))
        batch = prepare_example(processor, image, prompt, target, task=task)
        value, _ = loss(model, batch)
        total += value.item()
    return {"questions": len(rows), "answer_ce": total / len(rows)}


def train(args):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map
    from spatial_vqa.qwen.adapters import export_adapter

    order = PROTOCOL / "qwen25k.txt"
    ids = order.read_text().splitlines()
    if len(ids) != 25000 or digest_file(order) != "e1a77379ddea64341f07b9a3c70f9e2eff593e4bae5b2f2cca1223177aa1100c":
        raise ValueError("Changed Qwen training order")
    rows = load_rows(args.train, ids)
    validation = load_rows(args.validation, (PROTOCOL / "qwen_validation512.txt").read_text().splitlines())
    grounded = args.objective == "grounded"
    if len(validation) != 512 or sum("grounding" in row for row in rows) != 20318:
        raise ValueError("Changed evaluation or grounding population")
    identity = {"objective": args.objective, "order_sha256": digest_file(order),
                "base_revision": "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                "initial_state_sha256": digest_file(args.initial / "state.json"),
                "train_sha256": digest_file(args.train), "validation_sha256": digest_file(args.validation)}
    model, processor, optimizer = build(args.base)
    checkpoints = args.output / "checkpoints"
    checkpoints.mkdir(exist_ok=True)
    complete = sorted(checkpoints.glob("step-[0-9][0-9][0-9][0-9]"))
    if complete:
        progress = restore_state(complete[-1], model, optimizer, identity)
    else:
        progress = restore_state(args.initial, model, optimizer, {"kind": "shared-zero-step", "seed": 17})
        if progress != {"updates": 0, "qa_tasks": 0, "grounding_tasks": 0}:
            raise ValueError("The control requires a zero-update initial checkpoint")
    value_and_grad = nn.value_and_grad(model, loss)
    for step in range(progress["updates"], 3125):
        gradient_sum = None
        losses = []
        for row in rows[step * 8:(step + 1) * 8]:
            for image, prompt, target, task in tasks(row, args.images, grounded):
                batch = prepare_example(processor, image, prompt, target, task=task)
                (value, _), gradients = value_and_grad(model, batch)
                mx.eval(value, gradients)
                losses.append(float(value))
                gradient_sum = gradients if gradient_sum is None else tree_map(lambda a, b: a + b, gradient_sum, gradients)
                mx.eval(gradient_sum)
                progress["grounding_tasks" if task == "grounding" else "qa_tasks"] += 1
        gradients = tree_map(lambda g: g / 8, gradient_sum)
        gradients, norm = optim.clip_grad_norm(gradients, 1.)
        if not math.isfinite(float(norm)) or not all(map(math.isfinite, losses)):
            raise FloatingPointError("Nonfinite Qwen update")
        optimizer.learning_rate = 1e-4 * min(step + 1, 100) / 100
        optimizer.update(model, gradients)
        mx.eval(model.trainable_parameters(), optimizer.state)
        progress["updates"] = step + 1
        if progress["updates"] % 250 == 0 or progress["updates"] == 3125:
            save_state(checkpoints / f"step-{step + 1:04d}", model, optimizer, progress, identity)
            print(json.dumps(progress), flush=True)
    if progress != {"updates": 3125, "qa_tasks": 25000, "grounding_tasks": 20318 if grounded else 0}:
        raise ValueError("Unexpected terminal training budget")
    destination = args.output / "final"
    if not destination.exists():
        with tempfile.TemporaryDirectory(dir=args.output) as stage:
            folder = Path(stage) / "final"
            export_adapter(model, folder)
            (folder / "validation.json").write_text(json.dumps(validate(model, processor, validation, args.images), indent=2) + "\n")
            folder.rename(destination)


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("init")
    run = commands.add_parser("train")
    for command in (create, run):
        command.add_argument("--base", type=Path)
        command.add_argument("--output", type=Path, required=True)
    run.add_argument("--objective", choices=("answer-only", "grounded"), required=True)
    for name in ["initial", "train", "validation", "images"]:
        run.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    with run_lock(args.output):
        if args.command == "init":
            model, _, optimizer = build(args.base)
            save_state(args.output / "initial", model, optimizer,
                       {"updates": 0, "qa_tasks": 0, "grounding_tasks": 0},
                       {"kind": "shared-zero-step", "seed": 17})
        else:
            train(args)


if __name__ == "__main__":
    main()
