from functools import wraps
from pathlib import Path

MAX_SEQUENCE_LENGTH = 2048
MIN_PIXELS = 8192
MAX_PIXELS = 4194304
GROUNDING_WEIGHT = 0.1

def checkpoint_required(input_tokens: int, *, enabled: bool = True,
                        threshold: int | None = None, training: bool = True) -> bool:
    if not isinstance(enabled, bool) or not isinstance(training, bool):
        raise ValueError("Checkpoint enabled/training flags must be booleans")
    if isinstance(input_tokens, bool) or not isinstance(input_tokens, int) or input_tokens < 1:
        raise ValueError("Input token count must be a positive integer")
    if threshold is not None:
        if isinstance(threshold, bool) or not isinstance(threshold, int) or not 1 <= threshold <= MAX_SEQUENCE_LENGTH:
            raise ValueError("Checkpoint threshold must be an integer between 1 and 2048")
        if not enabled:
            raise ValueError("An adaptive threshold requires checkpointing to be enabled")
    return enabled and training and (threshold is None or input_tokens > threshold)


def configure_language_checkpointing(layers, *, enabled: bool = True,
                                    threshold: int | None = None) -> None:
    checkpoint_required(1, enabled=enabled, threshold=threshold)
    if not layers:
        raise ValueError("Cannot configure an empty decoder stack")
    import mlx.core as mx

    for layer in layers:
        object.__setattr__(layer, "_qwen_checkpoint_policy", (enabled, threshold))
        cls = type(layer)
        current = cls.__call__
        if getattr(current, "_qwen_checkpoint_dispatcher", False):
            continue


        if not enabled and not getattr(current, "_vlm_checkpoint_enabled", False):
            continue
        original = current
        while getattr(original, "_vlm_checkpoint_enabled", False):
            unwrapped = getattr(original, "__wrapped__", None)
            if unwrapped is None:
                raise RuntimeError("Cannot safely unwrap an unknown checkpoint implementation")
            original = unwrapped

        def make_dispatcher(original_call, fallback_call):
            @wraps(original_call)
            def dispatch(instance, x, *args, **kwargs):
                policy = getattr(instance, "_qwen_checkpoint_policy", None)
                if policy is None:
                    return fallback_call(instance, x, *args, **kwargs)
                if x.ndim != 3:
                    raise ValueError("Expected decoder hidden states [batch,tokens,width]")
                use_checkpoint = checkpoint_required(
                    int(x.shape[1]), enabled=policy[0], threshold=policy[1],
                    training=bool(getattr(instance, "training", True)),
                )
                if not use_checkpoint:
                    return original_call(instance, x, *args, **kwargs)

                def inner(parameters, x, *args, **kwargs):
                    instance.update(parameters)
                    return original_call(instance, x, *args, **kwargs)

                return mx.checkpoint(inner)(instance.trainable_parameters(), x, *args, **kwargs)

            dispatch._qwen_checkpoint_dispatcher = True
            dispatch._vlm_checkpoint_enabled = True
            dispatch._qwen_original_call = original_call
            return dispatch

        cls.__call__ = make_dispatcher(original, current)


def completion_span(full_ids, prefix_ids, eos_id: int,
                    max_length: int = MAX_SEQUENCE_LENGTH) -> dict[str, int]:
    full, prefix = [int(x) for x in full_ids], [int(x) for x in prefix_ids]
    if not prefix or len(full) <= len(prefix) + 1:
        raise ValueError("Expected a nonempty assistant completion followed by EOS")
    if max_length < 1 or len(full) > max_length:
        raise ValueError(f"Sequence length {len(full)} exceeds {max_length}; truncation is disabled")
    if full[:len(prefix)] != prefix:
        raise ValueError("Assistant prefix is not an exact token prefix of the full example")
    if full[-1] != int(eos_id):
        raise ValueError("Assistant sequence must end exactly at EOS")
    if int(eos_id) in full[len(prefix):-1]:
        raise ValueError("Unexpected EOS inside assistant completion")
    return dict(prefix_tokens=len(prefix), completion_tokens=len(full) - len(prefix),
                input_tokens=len(full) - 1, full_tokens=len(full),
                first_predictor=len(prefix) - 1, last_predictor=len(full) - 2)


def render_example(tokenizer, image_path: str | Path, prompt: str,
                   completion: str) -> tuple[str, str]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Empty user prompt")
    if not isinstance(completion, str) or not completion.strip():
        raise ValueError("Empty assistant completion")

    for text in (prompt, completion):
        if any(marker in text for marker in ("<|im_start|>", "<|im_end|>",
                                             "<|image_pad|>", "<|video_pad|>")):
            raise ValueError("Unexpected native special token in dataset text")
    messages = [{"role": "user", "content": [
        {"type": "image", "image": str(image_path)},
        {"type": "text", "text": prompt}]}]
    prefix = tokenizer.apply_chat_template(messages, tokenize=False,
                                          add_generation_prompt=True, enable_thinking=False)
    full = tokenizer.apply_chat_template(messages + [{"role": "assistant", "content": completion}],
                                        tokenize=False, add_generation_prompt=False,
                                        enable_thinking=False)
    eos = tokenizer.eos_token
    if not eos or not full.endswith(eos + "\n"):
        raise ValueError("Pinned native template no longer ends in EOS plus newline")
    full = full[:-1]
    if full != prefix + completion.strip() + eos:
        raise ValueError("Native nonthinking template/prefix differs from the expected completion format")
    if prefix.count("<|image_pad|>") != 1 or full.count("<|image_pad|>") != 1:
        raise ValueError("Expected exactly one image placeholder")
    return prefix, full


def prepare_example(processor, image_path: str | Path, prompt: str, completion: str,
                    *, task: str = "answer", max_length: int = MAX_SEQUENCE_LENGTH) -> dict:
    import numpy as np
    from PIL import Image

    if task not in ("answer", "qa", "grounding"):
        raise ValueError("Unknown task: " + task)
    if not 0 < int(max_length) <= MAX_SEQUENCE_LENGTH:
        raise ValueError("The pilot sequence limit must be between 1 and 2048")
    image_path = Path(image_path).resolve(strict=True)
    prefix, full = render_example(processor.tokenizer, image_path, prompt, completion)
    with Image.open(image_path) as source:
        original_width, original_height = source.size
        image = source.convert("RGB")
        visual = processor.image_processor(images=[image], min_pixels=MIN_PIXELS,
                                            max_pixels=MAX_PIXELS)
    grid = np.asarray(visual["image_grid_thw"], dtype=np.int32)
    if grid.shape != (1, 3) or grid[0, 0] != 1 or np.any(grid <= 0):
        raise ValueError("Expected one still-image grid")
    merge = int(processor.image_processor.merge_size)
    if merge != 2 or int(processor.image_processor.patch_size) != 16:
        raise ValueError("Unexpected Qwen3.5 spatial merger/patch size")
    if int(grid.prod()) % (merge * merge):
        raise ValueError("Image grid cannot be spatially merged exactly")
    image_tokens = int(grid.prod()) // (merge * merge)
    image_marker = processor.image_token
    prefix = prefix.replace(image_marker, image_marker * image_tokens, 1)
    full = full.replace(image_marker, image_marker * image_tokens, 1)
    token_kwargs = dict(add_special_tokens=False, padding=False, truncation=False)
    prefix_ids = processor.tokenizer(prefix, **token_kwargs)["input_ids"]
    full_ids = processor.tokenizer(full, **token_kwargs)["input_ids"]
    span = completion_span(full_ids, prefix_ids, processor.tokenizer.eos_token_id, max_length)
    image_id = int(processor.image_token_id)
    if full_ids.count(image_id) != image_tokens or prefix_ids.count(image_id) != image_tokens:
        raise ValueError("Image token expansion is not exact")
    pixels = np.ascontiguousarray(visual["pixel_values"], dtype=np.float32)
    if pixels.ndim != 2 or pixels.shape[0] != int(grid.prod()) or not np.isfinite(pixels).all():
        raise ValueError("Invalid processed image tensor")
    if processor.tokenizer.decode(full_ids[len(prefix_ids):-1], skip_special_tokens=False) != completion.strip():
        raise ValueError("Completion tokenization did not preserve the complete target string")
    mask = np.zeros((1, span["input_tokens"]), dtype=np.bool_)
    mask[:, -span["completion_tokens"]:] = True
    return {
        "input_ids": np.asarray([full_ids[:-1]], dtype=np.int32),
        "labels": np.asarray([full_ids[len(prefix_ids):]], dtype=np.int32),
        "loss_mask": mask,
        "pixel_values": pixels,
        "image_grid_thw": np.ascontiguousarray(grid),
        "task_weight": GROUNDING_WEIGHT if task == "grounding" else 1.0,
        "task": "grounding" if task == "grounding" else "answer",
        "metadata": dict(span, image_tokens=image_tokens, image_width=original_width,
                         image_height=original_height, processed_height=int(grid[0, 1]) * 16,
                         processed_width=int(grid[0, 2]) * 16),
    }

def loss(model, batch):
    import mlx.core as mx
    import mlx.nn as nn
    meta = batch["metadata"]
    count = int(meta["completion_tokens"])
    if batch["labels"].shape != (1, count) or batch["input_ids"].shape != (1, meta["input_tokens"]):
        raise ValueError("Prepared task dimensions changed")
    output = model(mx.array(batch["input_ids"]),
                   pixel_values=mx.array(batch["pixel_values"]),
                   image_grid_thw=mx.array(batch["image_grid_thw"]),
                   cache=None, logits_to_keep=count)
    logits = output.logits
    if logits.shape != (1, count, 248320):
        raise ValueError("Unexpected completion-only logits shape")
    labels = mx.array(batch["labels"])
    ce = nn.losses.cross_entropy(logits.astype(mx.float32), labels, reduction="mean")
    weight = float(batch["task_weight"])
    return ce * weight, dict(unweighted_ce=ce, task_weight=weight,
                             completion_tokens=count, input_tokens=meta["input_tokens"],
                             image_tokens=meta["image_tokens"])
