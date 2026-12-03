import argparse
from pathlib import Path

QA_PROMPT = "Answer the question about the image with only a short answer (one word or a short phrase). Do not explain.\nQuestion: {question}\nAnswer:"
BINARY_PROMPT = "Answer the question about the image with only yes or no. Do not explain.\nQuestion: {question}\nAnswer:"


def add_model_options(parser, allow_ollama=False):
    models = parser.add_mutually_exclusive_group(required=True)
    models.add_argument("--model-dir", type=Path)
    if allow_ollama:
        models.add_argument("--ollama", choices=("qwen3.5:4b", "qwen3.5:9b"))
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--roberta-dir", type=Path)
    parser.add_argument("--vision-dir", type=Path)
    parser.add_argument("--jepa-source", type=Path)
    parser.add_argument("--jepa-checkpoint", type=Path)


def load_predictor(args):
    if getattr(args, "ollama", None):
        from .ollama import OllamaPredictor
        return "generative", OllamaPredictor(args.ollama)
    directory = args.model_dir.expanduser().resolve(strict=True)
    if (directory / "fusion_config.json").is_file():
        from .fusion import FusionPredictor
        model = FusionPredictor.from_pretrained(
            directory, device=args.device, roberta_dir=args.roberta_dir, vision_dir=args.vision_dir,
            jepa_source=args.jepa_source, jepa_checkpoint=args.jepa_checkpoint,
        )
        return "fusion", model
    if (directory / "adapter_config.json").is_file():
        from .qwen import load_model
        return "generative", load_model(directory, base_dir=args.base_dir)
    raise ValueError(f"Unrecognized Spatial VQA model directory: {directory}")


def answer(predictor, image, question, binary=False):
    family, model = predictor
    if not question.strip():
        raise ValueError("Supply a nonempty question")
    image = Path(image).expanduser().resolve(strict=True)
    if family == "fusion":
        output = model.predict(image, question)
        return output, bool(output.strip())
    prompt = (BINARY_PROMPT if binary else QA_PROMPT).format(question=question)
    return model.generate(image, prompt, max_tokens=16 if binary else 64)


def main():
    parser = argparse.ArgumentParser(description="Answer one visual question.")
    add_model_options(parser, allow_ollama=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    text, valid = answer(load_predictor(args), args.image, args.question)
    if not valid:
        parser.exit(1, "The model did not return a completed answer.\n")
    print(text)


if __name__ == "__main__":
    main()
