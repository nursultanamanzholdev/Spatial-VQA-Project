import json
from pathlib import Path

from .adapters import restore_adapter
from .runtime import CONTEXT_LIMIT, build_model, digest, prepare_image

QA_PROMPT = (
    "Answer the question about the image with only a short answer "
    "(one word or a short phrase). Do not explain.\nQuestion: {question}\nAnswer:"
)
SPECIAL_TOKENS = (
    "<|im_start|>", "<|im_end|>", "<|image_pad|>", "<|video_pad|>",
    "<|vision_start|>", "<|vision_end|>"
)


class QwenSession:
    def __init__(self, model_dir, base_dir=None):
        directory = Path(model_dir).resolve(strict=True)
        card = directory / "spatial_vqa.json"
        if card.is_file():
            metadata = json.loads(card.read_text(encoding="utf-8"))
            if metadata["adapter_sha256"] != digest(directory / "adapter_model.safetensors"):
                raise ValueError("Adapter bytes do not match the release manifest")
        self.model, self.processor = build_model(base_dir)
        restore_adapter(self.model, directory)
        self.eos_ids = {int(self.processor.tokenizer.eos_token_id)}
        for config in (self.model.config, self.model.config.text_config):
            eos = getattr(config, "eos_token_id", None)
            if eos is not None:
                self.eos_ids.update(int(x) for x in (eos if isinstance(eos, (list, tuple)) else [eos]))

    def answer(self, image, question, max_tokens=64):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("A question is required")
        return self.answer_prompt(image, QA_PROMPT.format(question=question), max_tokens=max_tokens)

    def answer_prompt(self, image, prompt, max_tokens=64):
        return self.generate(image, prompt, max_tokens=max_tokens)[0]

    def generate(self, image, prompt, max_tokens=64):
        import mlx.core as mx
        from mlx_vlm.generate import generate_step

        if not isinstance(prompt, str) or not prompt.strip() or any(tag in prompt for tag in SPECIAL_TOKENS):
            raise ValueError("Expected a plain-text prompt")
        if type(max_tokens) is not int or not 1 <= max_tokens <= 64:
            raise ValueError("Generation length must be between 1 and 64 tokens")
        path = Path(image).expanduser().resolve(strict=True)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": str(path)}, {"type": "text", "text": prompt}
        ]}]
        tokenizer = self.processor.tokenizer
        prefix = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        if not prefix.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"):
            raise ValueError("Unexpected Qwen chat template")
        text, pixels, grid = prepare_image(self.processor, path, prefix)
        ids = tokenizer(text, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
        if ids.count(int(self.processor.image_token_id)) != int(grid.prod()) // 4:
            raise ValueError("Image placeholder count does not match the feature grid")
        if not ids or len(ids) + max_tokens > CONTEXT_LIMIT:
            raise ValueError(f"Prompt and answer budget exceed {CONTEXT_LIMIT} tokens")
        language = self.model.language_model
        language._position_ids = None
        language._rope_deltas = None
        mx.random.seed(17)
        tokens = generate_step(
            mx.array([ids], dtype=mx.int32), self.model, mx.array(pixels), None,
            image_grid_thw=mx.array(grid), max_tokens=max_tokens, temperature=0.0,
            top_p=1.0, top_k=20, min_p=0.0, repetition_penalty=1.0,
            presence_penalty=0.0, frequency_penalty=0.0, seed=17,
            prompt_cache=None, max_kv_size=None, kv_bits=None, prefill_step_size=None,
            draft_model=None, verbose=False,
        )
        answer = []
        stopped = False
        try:
            for token, _ in tokens:
                token = int(token)
                if token in self.eos_ids:
                    stopped = True
                    break
                answer.append(token)
                if len(answer) >= max_tokens:
                    break
        finally:
            tokens.close()
            mx.synchronize()
            language._position_ids = None
            language._rope_deltas = None
            mx.clear_cache()
        text = tokenizer.decode(answer, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        invalid_markers = ("<think>", "</think>", "<tool_call>", "</tool_call>")
        valid = stopped and bool(text.strip()) and not any(marker in text for marker in invalid_markers)
        return text, valid


def load_model(model_dir, base_dir=None):
    return QwenSession(model_dir, base_dir=base_dir)


def predict(model_dir, image, question, base_dir=None):
    return load_model(model_dir, base_dir=base_dir).answer(image, question)
