import hashlib
import importlib
import os
from pathlib import Path
import sys

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torchvision.transforms.functional import normalize, to_tensor
from transformers import AutoModel, AutoTokenizer


ROBERTA_ID = "FacebookAI/roberta-base"
ROBERTA_REVISION = "e2da8e2f811d1448a5b465c236feacd80ffbac7b"
ROBERTA_FILES = {
    "model.safetensors": "5bde1d28afb363d0103324efeb5afc8b2b397fe5e04beabb9b1ef355255ade81",
    "config.json": "ef0185e2aae6e06c5f105a285006952c340e20c7dbf43c86ec82601b13fc45e9",
    "merges.txt": "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5",
    "tokenizer.json": "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e",
    "tokenizer_config.json": "994f46754c5bf4014f1aa92d34b1374319c3a6b3f702105cd5b742beaecd18ce",
    "vocab.json": "9e7f63c2d15d666b52e21d250d2e513b87c9b713cfa6987a82ed89e5e6e50655",
}
DINO_ID = "facebook/dinov3-vitb16-pretrain-lvd1689m"
DINO_REVISION = "5931719e67bbdb9737e363e781fb0c67687896bc"
DINO_FILES = {
    "model.safetensors": "9a21ac3df0c63839d62612dda6f454d816c25611cc7a52966ed5a5a94921dc8b",
    "config.json": "3c9cc418f4622fd6d5587fd142b6f3cba0ba6a69f67ced907d8b7f26118451ec",
}
JEPA_REVISION = "204698b45b3712590f06245fbfba32d3be539812"
JEPA_NAME = "vjepa2_1_vitb_dist_vitG_384.pt"
JEPA_URL = "https://dl.fbaipublicfiles.com/vjepa2/" + JEPA_NAME
JEPA_SHA256 = "848a77c33cc9e6649ed2119c9bea1e2c569bcdab9539ff3e7c02ccc2959ddf4d"
JEPA_SOURCE_FILES = {
    "app/vjepa_2_1/models/vision_transformer.py": "d2932eabeba684d8f558302a13cfd4be70a0170ee5112f5a794652d0a29089b9",
    "app/vjepa_2_1/models/utils/modules.py": "64be6a87bd9f18d385f4e44186db3347d1665e18a1f0511d51d3b305531562e2",
    "app/vjepa_2_1/models/utils/patch_embed.py": "29e11ab97ab3ccdef107d6a7d0d7b374b58e712076cc3561f07b7e603c9b5165",
    "src/masks/utils.py": "833f111a0fa5ffdbd3a6412e2dace2517c3c178f49c14f8bb631d9f6a070dfd0",
    "src/utils/tensors.py": "782b58bd2af456e184750e5318ab773105108383f61b280fe4c7a90f46add2c8",
}
JEPA_CACHE = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "spatial-vqa" / JEPA_REVISION


def file_sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_file(path, expected):
    if file_sha256(path) != expected:
        raise ValueError(f"File differs from the selected release: {path}")


def pinned_directory(local_path, identifier, revision, files):
    if local_path is None:
        local_path = snapshot_download(identifier, revision=revision, allow_patterns=list(files))
    path = Path(local_path).expanduser()
    for name, expected in files.items():
        verify_file(path / name, expected)
    return path


def load_text(roberta_dir=None):
    location = pinned_directory(roberta_dir or os.getenv("SPATIAL_VQA_ROBERTA_DIR"),
                                ROBERTA_ID, ROBERTA_REVISION, ROBERTA_FILES)
    tokenizer = AutoTokenizer.from_pretrained(location, local_files_only=True, use_fast=True,
                                               add_prefix_space=False, trust_remote_code=False)
    tokenizer.padding_side = tokenizer.truncation_side = "right"
    model, info = AutoModel.from_pretrained(location, add_pooling_layer=False, dtype=torch.float32,
                                             attn_implementation="sdpa", local_files_only=True,
                                             trust_remote_code=False, output_loading_info=True)
    if (model.__class__.__name__ != "RobertaModel" or len(model.encoder.layer) != 12
            or any(info[key] for key in ("missing_keys", "mismatched_keys", "error_msgs"))
            or any(not name.startswith("lm_head.") for name in info["unexpected_keys"])):
        raise ValueError("Could not restore the pinned RoBERTa encoder")
    return tokenizer, model.eval().requires_grad_(False)


def tokenize_questions(tokenizer, questions):
    if not questions or any(not isinstance(question, str) or not question.strip() for question in questions):
        raise ValueError("Questions must be nonempty strings")
    batch = tokenizer(questions, padding=True, truncation=False, add_special_tokens=True,
                      return_attention_mask=True, return_tensors="pt")
    if batch["input_ids"].shape[1] > 64:
        raise ValueError("Each question must fit within 64 tokens including special tokens")
    if ((batch["input_ids"] == tokenizer.pad_token_id) & batch["attention_mask"].bool()).any():
        raise ValueError("Question text cannot contain a literal padding token")
    return batch


def load_jepa(jepa_source, jepa_checkpoint):
    source = Path(jepa_source or os.getenv("SPATIAL_VQA_JEPA_SOURCE") or JEPA_CACHE / "source").expanduser().resolve()
    checkpoint = Path(jepa_checkpoint or os.getenv("SPATIAL_VQA_JEPA_CHECKPOINT") or JEPA_CACHE / JEPA_NAME).expanduser()
    if not source.is_dir() or not checkpoint.is_file():
        raise FileNotFoundError("Install the pinned encoder with python -m spatial_vqa.fusion.prepare_jepa "
                                "or supply the local V-JEPA source directory and checkpoint")
    for relative, expected in JEPA_SOURCE_FILES.items():
        verify_file(source / relative, expected)
    verify_file(checkpoint, JEPA_SHA256)
    sys.path.insert(0, str(source))
    try:
        implementation = importlib.import_module("app.vjepa_2_1.models.vision_transformer")
        for relative in JEPA_SOURCE_FILES:
            name = relative[:-3].replace("/", ".")
            if Path(sys.modules[name].__file__).resolve() != source / relative:
                raise ValueError(f"Imported V-JEPA module has an unexpected location: {name}")
    finally:
        sys.path.remove(str(source))
    model = implementation.vit_base(img_size=(384, 384), patch_size=16, num_frames=64,
                                    tubelet_size=2, use_sdpa=True, use_silu=False, wide_silu=True,
                                    uniform_power=False, use_rope=True, img_temporal_dim_size=1,
                                    interpolate_rope=True)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = {name.removeprefix("module.").removeprefix("backbone."): value
               for name, value in payload["ema_encoder"].items()}
    model.load_state_dict(weights, strict=True)
    return model.eval().requires_grad_(False)


def load_vision(family, *, vision_dir=None, jepa_source=None, jepa_checkpoint=None):
    if family == "vjepa21":
        return load_jepa(jepa_source, jepa_checkpoint)
    if family != "dinov3":
        raise ValueError(f"Unknown visual encoder: {family}")
    location = pinned_directory(vision_dir or os.getenv("SPATIAL_VQA_DINO_DIR"),
                                DINO_ID, DINO_REVISION, DINO_FILES)
    model, info = AutoModel.from_pretrained(location, dtype=torch.float32, attn_implementation="sdpa",
                                             local_files_only=True, trust_remote_code=False,
                                             output_loading_info=True)
    if (model.__class__.__name__ != "DINOv3ViTModel"
            or any(info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"))):
        raise ValueError("Could not restore the pinned DINOv3 encoder")
    return model.eval().requires_grad_(False)


def preprocess_image(image):
    rgb = image.convert("RGB").resize((384, 384), resample=Image.Resampling.BICUBIC)
    return normalize(to_tensor(rgb), mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def encode_patches(vision, family, pixels):
    if pixels.ndim != 4 or tuple(pixels.shape[1:]) != (3, 384, 384) or pixels.dtype != torch.float32:
        raise ValueError("Expected FP32 image pixels of shape [batch,3,384,384]")
    if family == "vjepa21":
        patches = vision(pixels.unsqueeze(2))
    elif family == "dinov3":
        hidden = vision(pixel_values=pixels, return_dict=True).last_hidden_state
        patches = hidden[:, 1 + vision.config.num_register_tokens:, :]
    else:
        raise ValueError(f"Unknown visual encoder: {family}")
    if tuple(patches.shape) != (len(pixels), 576, 768) or patches.dtype != torch.float32:
        raise ValueError("Visual encoder returned an invalid patch tensor")
    return patches
