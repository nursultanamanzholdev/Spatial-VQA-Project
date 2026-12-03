import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from spatial_vqa.fusion.backbones import DINO_REVISION, JEPA_REVISION, ROBERTA_REVISION, load_text, load_vision
from spatial_vqa.fusion.heads import GroundedHead

from .annotations import mention_tokens
from .dino_head import DinoGroundedHead, grounding_per_question as dino_grounding_per_question
from .fusion_objective import AnswerHead, QuestionOnlyHead, grounding_per_question
from .prepare import PROTOCOL
from .io import digest_file, fresh_output, json_line, replace_json, run_lock


STAGES = ("question-only", "pooled", "patch", "continued-patch", "vision-tuned", "grounded", "grounded-tuned")
PARENT = {"continued-patch": "patch", "vision-tuned": "patch", "grounded-tuned": "grounded"}
VISUAL_SUFFIX = ("blocks.10.", "blocks.11.", "norms_block.3.")
TEXT_SUFFIX = ("encoder.layer.10.", "encoder.layer.11.")
SUFFIX_ARGS = dict(mask=None, T=1, H_patches=24, W_patches=24, return_attn=False, mode="img")


class Manifest:
    def __init__(self, path):
        self.path = path
        self.stream = path.open("rb")
        self.offsets = []
        pos = 0
        for line in self.stream:
            self.offsets.append(pos)
            pos += len(line)

    def __len__(self):
        return len(self.offsets)

    def get(self, index):
        self.stream.seek(self.offsets[int(index)])
        return json.loads(self.stream.readline())


class Cache:
    def __init__(self, directory, family, use_prefix):
        info = json.loads((directory / "index.json").read_text())
        ids = info["identity"]["image_ids"]
        if info["completed"] != len(ids) or info["identity"]["family"] != family:
            raise ValueError("Incomplete or incompatible feature cache")
        if use_prefix and not info["identity"]["prefix"]:
            raise ValueError("Vision-tuned training requires raw block-10 inputs")
        self.index = {value: i for i, value in enumerate(ids)}
        path = directory / ("prefix.npy" if use_prefix else "final.npy")
        self.values = np.load(path, mmap_mode="r", allow_pickle=False)
        if self.values.shape != (len(ids), 576, 768) or self.values.dtype != np.float32:
            raise ValueError("Invalid visual feature data")

    def batch(self, rows, device):
        indices = [self.index[row["image_id"]] for row in rows]
        return torch.from_numpy(self.values[indices]).to(device)


class System:
    def __init__(self, args):
        self.stage, self.family, self.device = args.stage, args.family, args.device
        self.vocab = json.loads((PROTOCOL / "answers.json").read_text())
        self.classes = {answer: i for i, answer in enumerate(self.vocab)}
        self.tokenizer, self.text = load_text(args.text_dir)
        self.text.to(args.device)
        self.vision = None
        self.cache = None
        if self.stage != "question-only":
            if not args.cache:
                raise ValueError("A completed feature cache is required for this stage")
            self.cache = Cache(args.cache, self.family, self.stage == "vision-tuned")
        if self.stage == "vision-tuned":
            if args.family != "vjepa21":
                raise ValueError("Only V-JEPA 2.1 has a visual-tuning stage")
            self.vision = load_vision(self.family, jepa_source=args.jepa_source,
                                      jepa_checkpoint=args.jepa_checkpoint).to(args.device)
            for name, param in self.vision.named_parameters():
                param.requires_grad_(name.startswith(VISUAL_SUFFIX))
        if self.stage == "grounded-tuned":
            for name, param in self.text.named_parameters():
                param.requires_grad_(name.startswith(TEXT_SUFFIX))
        torch.manual_seed(17)
        if self.stage.startswith("grounded"):
            self.head = DinoGroundedHead() if self.family == "dinov3" else GroundedHead(len(self.vocab))
        elif self.stage == "question-only":
            self.head = QuestionOnlyHead(len(self.vocab))
        else:
            self.head = AnswerHead(len(self.vocab))
        self.head.to(self.device)
        self.mode(False)

    def mode(self, training):
        self.text.eval()
        if self.stage == "grounded-tuned":
            for layer in self.text.encoder.layer[10:]:
                layer.train(training)
        if self.vision is not None:
            self.vision.eval()
            for layer in self.vision.blocks[10:]:
                layer.train(training)
            self.vision.norms_block[-1].train(training)
        self.head.train(training)

    def optimizer(self):
        head_lr = 1e-4 if self.stage in PARENT else 3e-4
        groups = []
        for module, rate in [(self.head, head_lr), (self.text, 1e-5), (self.vision, 1e-5)]:
            if module is None:
                continue
            for decay in (True, False):
                params = [p for p in module.parameters() if p.requires_grad and (p.ndim >= 2) == decay]
                if params:
                    groups.append(dict(params=params, lr=rate, weight_decay=.01 if decay else 0.))
        return torch.optim.AdamW(groups, betas=(.9, .999), eps=1e-8, foreach=False, fused=False)

    def weights(self):
        tensors = {"head." + k: v.detach().cpu().contiguous() for k, v in self.head.state_dict().items()}
        for prefix, model, names in [("text.", self.text, TEXT_SUFFIX), ("vision.", self.vision, VISUAL_SUFFIX)]:
            if model is None or (prefix == "text." and self.stage != "grounded-tuned"):
                continue
            tensors.update({prefix + k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()
                            if k.startswith(names)})
        return tensors

    def restore_weights(self, values, parent=False):
        head = {k.removeprefix("head."): v for k, v in values.items() if k.startswith("head.")}
        self.head.load_state_dict(head, strict=True)
        if parent:
            if len(head) != len(values):
                raise ValueError("Expected a frozen-encoder parent")
            return
        expected = self.weights()
        if set(expected) != set(values):
            raise ValueError("Checkpoint tensor set changed")
        for prefix, model in [("text.", self.text), ("vision.", self.vision)]:
            subset = {k.removeprefix(prefix): v for k, v in values.items() if k.startswith(prefix)}
            if subset:
                result = model.load_state_dict(subset, strict=False)
                if result.unexpected_keys or any(k in result.missing_keys for k in subset):
                    raise ValueError("Incompatible tuned encoder state")

    def forward(self, rows, supervise=False):
        questions = [row["question"] for row in rows]
        encoded = self.tokenizer(questions, truncation=True, max_length=64, padding=True,
                                 return_tensors="pt", return_offsets_mapping=supervise, return_special_tokens_mask=supervise)
        valid = encoded["attention_mask"].to(self.device).bool()
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.stage == "grounded-tuned"):
            states = self.text(input_ids=encoded["input_ids"].to(self.device), attention_mask=valid,
                               return_dict=True).last_hidden_state
        targets = torch.tensor([self.classes.get(row["answer"], -1) for row in rows], device=self.device)
        ground_loss = None
        if self.stage == "question-only":
            scores = self.head(states, valid)
        else:
            patches = self.cache.batch(rows, self.device)
            if self.vision is not None:
                for block in self.vision.blocks[10:]:
                    patches, _ = block(patches, **SUFFIX_ARGS)
                patches = self.vision.norms_block[-1](patches)
            if self.stage.startswith("grounded"):
                scores, attention = self.head(states, valid, patches)
                if supervise:
                    if self.family == "dinov3":
                        ground_loss = dino_grounding_per_question(attention, aligned_mentions(rows, encoded)).sum()
                    else:
                        ground_loss = grounding_per_question(attention, mention_targets(rows, encoded)).sum()
            else:
                scores = self.head(states, valid, patches, pooled=self.stage == "pooled")
        return scores, targets, ground_loss


def aligned_mentions(rows, encoded):
    result = []
    for i, row in enumerate(rows):
        question_mentions = []
        offsets = encoded["offset_mapping"][i].tolist()
        special = encoded["special_tokens_mask"][i].tolist()
        for mention in row["mentions"]:
            aligned, _ = mention_tokens(row["question"], mention["span"], offsets, special)
            if aligned is not None:
                question_mentions.append({"token_positions": aligned[0], "box": mention["box"]})
        result.append(question_mentions)
    return result


def mention_targets(rows, encoded):
    qoff, toff, ids, boxes = [0], [0], [], []
    for question_mentions in aligned_mentions(rows, encoded):
        for mention in question_mentions:
            ids.extend(mention["token_positions"])
            boxes.append(mention["box"])
            toff.append(len(ids))
        qoff.append(len(boxes))
    return {"question_offsets": torch.tensor(qoff, dtype=torch.long),
            "token_offsets": torch.tensor(toff, dtype=torch.long), "token_indices": torch.tensor(ids, dtype=torch.long),
            "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)}


def rng_state(device):
    rng = {"cpu": torch.get_rng_state()}
    if device == "mps":
        rng["mps"] = torch.mps.get_rng_state()
    elif device == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state()
    return rng


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"].cpu())
    if device == "mps":
        torch.mps.set_rng_state(state["mps"].cpu())
    elif device == "cuda":
        torch.cuda.set_rng_state(state["cuda"].cpu())


def checkpoint(run, system, optimizer, scheduler, updates, identity):
    payload = {"identity": identity, "weights": system.weights(), "updates": updates,
               "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "rng": rng_state(system.device)}
    with tempfile.NamedTemporaryFile(dir=run, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, run / "resume.pt")
        finally:
            temporary.unlink(missing_ok=True)


@torch.no_grad()
def score(system, data, microbatch, ledger=None):
    system.mode(False)
    correct = spatial = spatial_correct = 0
    for start in range(0, len(data), microbatch):
        rows = [data.get(i) for i in range(start, min(start + microbatch, len(data)))]
        logits, _, _ = system.forward(rows)
        for row, choice in zip(rows, logits.argmax(1).tolist()):
            prediction = system.vocab[choice]
            match = prediction == row["answer"]
            correct += match
            spatial += row["is_spatial"]
            spatial_correct += match and row["is_spatial"]
            if ledger is not None:
                ledger.write(json_line(dict(qid=row["qid"], prediction=prediction, valid=True)))
    return dict(questions=len(data), correct=correct, spatial=spatial, spatial_correct=spatial_correct)


def train(args):
    system = System(args)
    training, validation = Manifest(args.train), Manifest(args.validation)
    if len(training) != 943000 or len(validation) != 132062:
        raise ValueError("Invalid GQA training or validation population")
    output = args.output
    parent_digest = None
    if args.stage in PARENT:
        if args.parent is None:
            raise ValueError("This stage requires its final epoch-3 parent")
        meta = json.loads((args.parent / "result.json").read_text())
        if (meta["family"], meta["stage"], meta["epoch"]) != (args.family, PARENT[args.stage], 3):
            raise ValueError("Incorrect stage parent")
        parent_digest = digest_file(args.parent / "model.safetensors")
        if parent_digest != meta["weights_sha256"]:
            raise ValueError("Parent checkpoint hash mismatch")
        system.restore_weights(load_file(str(args.parent / "model.safetensors")), parent=True)
    elif args.parent is not None:
        raise ValueError("Fresh stages cannot load a parent checkpoint")
    identity = {"stage": args.stage, "family": args.family, "train_sha256": digest_file(args.train),
                "validation_sha256": digest_file(args.validation), "parent_sha256": parent_digest,
                "microbatch": args.microbatch, "device": args.device,
                "cache_index_sha256": digest_file(args.cache / "index.json") if args.cache else None}
    system.mode(True)
    optimizer = system.optimizer()

    def factor(step):
        if step < 2211:
            return step / 2211
        return .5 * (1 + math.cos(math.pi * (step - 2211) / (44205 - 2211)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    updates = 0
    torch.manual_seed(17)
    if (output / "resume.pt").exists():
        saved = torch.load(output / "resume.pt", weights_only=True, map_location="cpu")
        if saved["identity"] != identity:
            raise ValueError("Incompatible training checkpoint")
        system.restore_weights(saved["weights"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        restore_rng(saved["rng"], args.device)
        updates = saved["updates"]
        del saved
    trainable = [p for group in optimizer.param_groups for p in group["params"]]
    orders = json.loads((PROTOCOL / "fusion_orders.json").read_text())
    for epoch in range(3):
        first = epoch * 14735
        seed = (20 if args.stage in PARENT else 17) + epoch
        order = np.random.default_rng(seed).permutation(len(training)).astype(np.int64, copy=False)
        archive = io.BytesIO()
        np.save(archive, order, allow_pickle=False)
        if hashlib.sha256(archive.getbuffer()).hexdigest() != orders[str(seed)]:
            raise ValueError("Fusion training order differs from the recorded permutation")
        system.mode(True)
        for step in range(max(0, updates - first), 14735):
            ids = order[step * 64:(step + 1) * 64]
            optimizer.zero_grad(set_to_none=True)
            for begin in range(0, len(ids), args.microbatch):
                rows = [training.get(i) for i in ids[begin:begin + args.microbatch]]
                logits, targets, ground_loss = system.forward(rows, supervise=args.stage.startswith("grounded"))
                total = F.cross_entropy(logits, targets, reduction="sum")
                if ground_loss is not None:
                    total = total + .1 * ground_loss
                (total / len(ids)).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True, foreach=False)
            optimizer.step()
            scheduler.step()
            updates += 1
            if updates % 500 == 0 or updates == first + 14735:
                checkpoint(output, system, optimizer, scheduler, updates, identity)
                print(json.dumps({"epoch": epoch + 1, "updates": updates}), flush=True)
        destination = output / f"epoch-{epoch + 1}"
        if destination.exists():
            continue
        if updates != first + 14735:
            raise ValueError("Missing epoch receipt preceding current resume state")
        with tempfile.TemporaryDirectory(dir=output) as stage:
            folder = Path(stage) / "epoch"
            folder.mkdir()
            save_file(system.weights(), str(folder / "model.safetensors"))
            receipt = score(system, validation, args.microbatch)
            receipt.update(epoch=epoch + 1, updates=updates, family=args.family, stage=args.stage,
                           weights_sha256=digest_file(folder / "model.safetensors"))
            replace_json(folder / "result.json", receipt)
            if args.stage == "grounded-tuned":
                (folder / "answers.json").write_bytes((PROTOCOL / "answers.json").read_bytes())
                config = {"format_version": 1, "model_type": "spatial_vqa_grounded_fusion",
                          "vision": {"family": args.family,
                                     "revision": DINO_REVISION if args.family == "dinov3" else JEPA_REVISION},
                          "text": {"revision": ROBERTA_REVISION, "tuned_layers": [10, 11]},
                          "files_sha256": {"model.safetensors": receipt["weights_sha256"],
                                           "answers.json": digest_file(folder / "answers.json")}}
                replace_json(folder / "fusion_config.json", config)
            folder.rename(destination)
    receipts = [json.loads((output / f"epoch-{e}" / "result.json").read_text()) for e in (1, 2, 3)]
    best = max(receipts, key=lambda r: (r["correct"], r["spatial_correct"], -r["epoch"]))
    replace_json(output / "selection.json", {"best_validation_epoch": best["epoch"], "final_epoch": 3})


def evaluate(args):
    system = System(args)
    result = json.loads((args.checkpoint / "result.json").read_text())
    path = args.checkpoint / "model.safetensors"
    if (result["family"], result["stage"], result["weights_sha256"]) != (args.family, args.stage, digest_file(path)):
        raise ValueError("Checkpoint identity mismatch")
    system.restore_weights(load_file(str(path)))
    data = Manifest(args.manifest)
    with fresh_output(args.output) as sink:
        print(json.dumps(score(system, data, args.microbatch, sink)))


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("train")
    for name in ["train", "validation"]:
        run.add_argument("--" + name, type=Path, required=True)
    run.add_argument("--parent", type=Path)
    test = commands.add_parser("evaluate")
    for name in ["manifest", "checkpoint"]:
        test.add_argument("--" + name, type=Path, required=True)
    for command in (run, test):
        command.add_argument("--stage", choices=STAGES, required=True)
        command.add_argument("--family", choices=("dinov3", "vjepa21"), required=True)
        command.add_argument("--cache", type=Path)
        command.add_argument("--text-dir", type=Path)
        command.add_argument("--jepa-source", type=Path)
        command.add_argument("--jepa-checkpoint", type=Path)
        command.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
        command.add_argument("--microbatch", type=int, default=16)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.microbatch <= 64:
        parser.error("--microbatch must be between 1 and 64")
    if args.command == "train":
        with run_lock(args.output):
            train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
