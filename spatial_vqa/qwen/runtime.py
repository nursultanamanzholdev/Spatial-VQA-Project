import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
from PIL import Image

MODEL_ID = "Qwen/Qwen3.5-4B"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
RANK = 8
ALPHA = 16
TRAINABLE_PARAMETERS = 7_188_480
MIN_PIXELS = 8_192
MAX_PIXELS = 4_194_304
CONTEXT_LIMIT = 8_192


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def resolve_base(base_dir=None):
    local = base_dir or os.environ.get("SPATIAL_VQA_QWEN_BASE")
    if local is None:
        from huggingface_hub import snapshot_download

        local = snapshot_download(MODEL_ID, revision=MODEL_REVISION, local_files_only=True)
    directory = Path(local).expanduser().resolve(strict=True)
    manifest_path = Path(__file__).with_name("base_files.json")
    files = json.loads(manifest_path.read_text(encoding="utf-8"))
    for filename, identity in files.items():
        source = directory / filename
        if source.stat().st_size != identity["bytes"] or digest(source) != identity["sha256"]:
            raise ValueError(f"Incorrect Qwen base file for revision {MODEL_REVISION}: {filename}")
    return directory


def expected_lora_targets():
    projections = ("q_proj", "k_proj", "v_proj", "o_proj")
    gated_projections = ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
    targets = []
    for layer in range(32):
        prefix = f"language_model.model.layers.{layer}."
        if (layer + 1) % 4 == 0:
            targets.extend(prefix + "self_attn." + name for name in projections)
        else:
            targets.extend(prefix + "linear_attn." + name for name in gated_projections)
    return targets


def build_model(base_dir=None, seed=17):
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten
    from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
    from mlx_vlm.trainer.peft.utils import get_peft_model
    from mlx_vlm.utils import load_model

    if not mx.metal.is_available():
        raise RuntimeError("Native Qwen inference and training require an Apple Metal device")
    mx.set_default_device(mx.gpu)
    directory = resolve_base(base_dir)
    model = load_model(directory, lazy=False, strict=True)
    processor = Qwen3VLProcessor.from_pretrained(
        str(directory), local_files_only=True, trust_remote_code=False
    )
    targets = expected_lora_targets()
    modules = dict(model.named_modules())
    for name in targets:
        layer = modules.get(name)
        if not isinstance(layer, nn.Linear) or layer.weight.dtype != mx.bfloat16:
            raise ValueError(f"Expected a BF16 language projection at {name}")
    random.seed(seed)
    np.random.seed(seed)
    mx.random.seed(seed)
    get_peft_model(
        model, linear_layers=targets, rank=RANK, alpha=ALPHA,
        dropout=0.0, freeze=True, verbose=False
    )
    factors = dict(tree_flatten(model.trainable_parameters()))
    if set(factors) != {key + suffix for key in targets for suffix in (".lora_a", ".lora_b")}:
        raise ValueError("Unexpected trainable Qwen parameters")
    if sum(x.size for x in factors.values()) != TRAINABLE_PARAMETERS:
        raise ValueError("Unexpected trainable parameter count")
    if any(x.dtype != mx.float32 for x in factors.values()):
        raise ValueError("Qwen LoRA factors must use FP32")
    model.train()
    model.vision_tower.eval()
    return model, processor


def prepare_image(processor, image_path, prefix):
    if prefix.count(processor.image_token) != 1:
        raise ValueError("The chat template must contain exactly one image placeholder")
    with Image.open(image_path) as source:
        visual = processor.image_processor(
            images=[source.convert("RGB")], min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
        )
    grid = np.ascontiguousarray(visual["image_grid_thw"], dtype=np.int32)
    if grid.shape != (1, 3) or grid[0, 0] != 1 or np.any(grid <= 0):
        raise ValueError("Expected one still-image patch grid")
    merge = int(processor.image_processor.merge_size)
    if merge != 2 or int(processor.image_processor.patch_size) != 16:
        raise ValueError("Unexpected Qwen patch geometry")
    num_patches = int(grid.prod())
    if num_patches % (merge * merge):
        raise ValueError("Patch grid cannot be merged")
    expanded = prefix.replace(
        processor.image_token, processor.image_token * (num_patches // (merge * merge)), 1
    )
    pixels = np.ascontiguousarray(visual["pixel_values"], dtype=np.float32)
    if pixels.ndim != 2 or pixels.shape[0] != num_patches or not np.isfinite(pixels).all():
        raise ValueError("Invalid image features")
    return expanded, pixels, grid
