import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from safetensors.numpy import load_file, save_file

from .runtime import ALPHA, MODEL_ID, MODEL_REVISION, RANK, TRAINABLE_PARAMETERS, expected_lora_targets


def hf_module(mlx_name):
    return "model.language_model." + mlx_name.removeprefix("language_model.model.")


def factor_names():
    for target in expected_lora_targets():
        prefix = "base_model.model." + hf_module(target)
        for factor in ("a", "b"):
            yield target + ".lora_" + factor, prefix + ".lora_" + factor.upper() + ".weight"


def adapter_config():
    return {
        "base_model_name_or_path": MODEL_ID,
        "revision": MODEL_REVISION,
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": RANK,
        "lora_alpha": ALPHA,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(hf_module(target) for target in expected_lora_targets()),
    }


def portable_factors(native):
    names = list(factor_names())
    if set(native) != {key for key, _ in names}:
        raise ValueError("The native adapter has an unexpected set of factors")
    portable = {}
    for key, target in names:
        value = np.asarray(native[key])
        if value.ndim != 2 or value.dtype != np.float32 or not np.isfinite(value).all():
            raise ValueError(f"Expected a finite FP32 matrix at {key}")
        rank_axis = 1 if key.endswith("lora_a") else 0
        if value.shape[rank_axis] != RANK:
            raise ValueError(f"Unexpected adapter rank at {key}")
        portable[target] = np.ascontiguousarray(value.T)
    if sum(value.size for value in portable.values()) != TRAINABLE_PARAMETERS:
        raise ValueError("Unexpected adapter parameter count")
    return portable


def write_adapter(native, directory):
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    factors = portable_factors(native)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        stage = Path(temporary) / "adapter"
        stage.mkdir()
        path = stage / "adapter_model.safetensors"
        save_file(factors, str(path), metadata={"format": "pt"})
        restored = load_file(str(path))
        if set(restored) != set(factors) or any(
            not np.array_equal(restored[key], value) for key, value in factors.items()
        ):
            raise ValueError("Serialized adapter differs from its source")
        (stage / "adapter_config.json").write_text(
            json.dumps(adapter_config(), indent=2) + "\n", encoding="utf-8"
        )
        os.rename(stage, directory)


def export_adapter(model, directory):
    from mlx.utils import tree_flatten

    write_adapter(dict(tree_flatten(model.trainable_parameters())), directory)


def restore_adapter(model, directory):
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    directory = Path(directory)
    actual_config = json.loads((directory / "adapter_config.json").read_text(encoding="utf-8"))
    expected = adapter_config()
    for key in expected:
        if actual_config.get(key) != expected[key]:
            raise ValueError(f"Incompatible adapter configuration field: {key}")
    source = load_file(str(directory / "adapter_model.safetensors"))
    names = list(factor_names())
    if set(source) != {key for _, key in names}:
        raise ValueError("Adapter factors are missing or exceed the expected target set")
    parameters = dict(tree_flatten(model.trainable_parameters()))
    replacements = []
    for mlx_key, peft_key in names:
        value = source[peft_key].T
        if value.dtype != np.float32 or value.shape != parameters[mlx_key].shape:
            raise ValueError(f"Incompatible adapter shape or data type: {peft_key}")
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite adapter tensor: {peft_key}")
        replacements.append((mlx_key, mx.array(np.ascontiguousarray(value))))
    model.update(tree_unflatten(replacements), strict=True)
    mx.eval(model.trainable_parameters())
    model.eval()
