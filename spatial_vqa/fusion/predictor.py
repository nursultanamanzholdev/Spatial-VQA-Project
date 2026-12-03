import json
from pathlib import Path

from PIL import Image
from safetensors.torch import load_file
import torch

from .backbones import encode_patches, load_text, load_vision, preprocess_image, tokenize_questions, verify_file
from .heads import GroundedHead, patch_coordinates


def copy_text_suffix(roberta, suffix):
    for index in (10, 11):
        prefix = f"encoder.layer.{index}."
        block_state = {key[len(prefix):]: value for key, value in suffix.items() if key.startswith(prefix)}
        roberta.encoder.layer[index].load_state_dict(block_state, strict=True)
    if any(not key.startswith(("encoder.layer.10.", "encoder.layer.11.")) for key in suffix):
        raise ValueError("Unexpected RoBERTa block in the compact model")


class FusionPredictor:
    def __init__(self, family, tokenizer, roberta, vision, head, answers, device):
        self.family = family
        self.tokenizer = tokenizer
        self.roberta = roberta.to(device).eval().requires_grad_(False)
        self.vision = vision.to(device).eval().requires_grad_(False)
        self.head = head.to(device).eval().requires_grad_(False)
        self.answers = answers
        self.device = device

    @classmethod
    def from_pretrained(cls, model_dir, *, device=None, roberta_dir=None, vision_dir=None,
                        jepa_source=None, jepa_checkpoint=None):
        folder = Path(model_dir)
        config = json.loads((folder / "fusion_config.json").read_text(encoding="utf-8"))
        if config["format_version"] != 1 or config["model_type"] != "spatial_vqa_grounded_fusion":
            raise ValueError("Unsupported Spatial VQA fusion package")
        for name in ("model.safetensors", "answers.json"):
            verify_file(folder / name, config["files_sha256"][name])
        answers = json.loads((folder / "answers.json").read_text(encoding="utf-8"))
        if not isinstance(answers, list) or len(answers) != 1833 or len(set(answers)) != len(answers):
            raise ValueError("Expected the ordered 1,833-class GQA answer vocabulary")
        tensors = load_file(str(folder / "model.safetensors"))
        if any(not key.startswith(("head.", "text.")) or value.dtype != torch.float32
               for key, value in tensors.items()):
            raise ValueError("Invalid tensor in the compact fusion model")
        head_state = {key.removeprefix("head."): value for key, value in tensors.items() if key.startswith("head.")}
        suffix = {key.removeprefix("text."): value for key, value in tensors.items() if key.startswith("text.")}
        head = GroundedHead(len(answers))
        head.load_state_dict(head_state, strict=True)
        if not torch.equal(head.patch_coordinates, patch_coordinates()):
            raise ValueError("Expected normalized patch centers in row-major order")
        tokenizer, roberta = load_text(roberta_dir)
        copy_text_suffix(roberta, suffix)
        family = config["vision"]["family"]
        vision = load_vision(family, vision_dir=vision_dir, jepa_source=jepa_source, jepa_checkpoint=jepa_checkpoint)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        return cls(family, tokenizer, roberta, vision, head, answers, torch.device(device))

    @torch.inference_mode()
    def logits(self, image, question):
        with Image.open(image) as picture:
            pixels = preprocess_image(picture).unsqueeze(0).to(self.device)
        inputs = tokenize_questions(self.tokenizer, [question])
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        tokens = self.roberta(**inputs, return_dict=True).last_hidden_state
        patches = encode_patches(self.vision, self.family, pixels)
        logits, _ = self.head(tokens, inputs["attention_mask"].bool(), patches)
        return logits[0].cpu()

    def predict(self, image, question):
        logits = self.logits(image, question)
        return self.answers[int(logits.argmax())]
