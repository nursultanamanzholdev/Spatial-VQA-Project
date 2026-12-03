import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from spatial_vqa.fusion.backbones import encode_patches, load_vision, preprocess_image

from .io import digest_file, replace_json, run_lock


def extract(args):
    images = {}
    for manifest in args.manifests:
        with manifest.open() as stream:
            for line in stream:
                row = json.loads(line)
                iid, relative = row["image_id"], row["image_path"]
                if iid in images and images[iid] != relative:
                    raise ValueError(f"Conflicting image path for {iid}")
                images[iid] = relative
    if args.prefix and args.family != "vjepa21":
        raise ValueError("Prefix caching applies only to V-JEPA 2.1")
    ids = sorted(images)
    identity = {"family": args.family, "image_ids": ids, "prefix": args.prefix,
                "manifest_sha256": [digest_file(p) for p in args.manifests]}
    index = args.output / "index.json"
    kinds = ["final", "prefix"] if args.prefix else ["final"]
    shape = (len(ids), 576, 768)
    previous = json.loads(index.read_text()) if index.is_file() else None
    if previous is not None and previous["identity"] != identity:
        raise ValueError("Cache identity changed")
    committed = previous["completed"] if previous is not None else 0
    cache = {}
    for kind in kinds:
        path = args.output / (kind + ".npy")
        if previous is None:
            cache[kind] = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
        else:
            cache[kind] = np.load(path, mmap_mode="r+", allow_pickle=False)
        if cache[kind].dtype != np.float32 or cache[kind].shape != shape:
            raise ValueError("Invalid cache shape or dtype")
    if previous is None:
        replace_json(index, {"identity": identity, "completed": 0})
    if committed == len(ids):
        return
    vision = load_vision(args.family, vision_dir=args.vision_dir, jepa_source=args.jepa_source,
                         jepa_checkpoint=args.jepa_checkpoint).to(args.device).eval()
    captured = {}

    def store_prefix(module, inputs, output):
        captured["prefix"] = output[0].detach().clone()

    hook = vision.blocks[9].register_forward_hook(store_prefix) if args.prefix else None
    try:
        with torch.inference_mode():
            for start in range(committed, len(ids), args.batch_size):
                selected = ids[start:start + args.batch_size]
                items = []
                for iid in selected:
                    with Image.open(args.images / images[iid]) as image:
                        items.append(preprocess_image(image))
                result = encode_patches(vision, args.family, torch.stack(items).to(args.device))
                captured["final"] = result
                for kind in kinds:
                    array = captured.pop(kind).detach().cpu().numpy()
                    if array.shape != (len(selected), 576, 768) or not np.isfinite(array).all():
                        raise ValueError("Unexpected encoder features")
                    cache[kind][start:start + len(selected)] = array
                if (start - committed) // args.batch_size % 32 == 31 or start + len(selected) == len(ids):
                    for array in cache.values():
                        array.flush()
                    replace_json(index, {"identity": identity, "completed": start + len(selected)})
    finally:
        if hook is not None:
            hook.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("dinov3", "vjepa21"), required=True)
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vision-dir", type=Path)
    parser.add_argument("--jepa-source", type=Path)
    parser.add_argument("--jepa-checkpoint", type=Path)
    parser.add_argument("--prefix", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="mps", choices=("mps", "cuda", "cpu"))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    with run_lock(args.output):
        extract(args)


if __name__ == "__main__":
    main()
