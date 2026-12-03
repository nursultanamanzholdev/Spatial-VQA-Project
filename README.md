# Spatial Visual Question Answering

Given a photograph and an English question, how well can a model identify the relevant objects and reason about their positions? This project compares two approaches on GQA and evaluates transfer to the controlled What’sUp photographs.

**Patch fusion** combines RoBERTa question tokens with dense V-JEPA 2.1 or DINOv3 image patches and selects an answer from 1,833 GQA classes. **Qwen3.5 adaptation** trains low-rank language adapters to generate short answers from the original photograph. Both approaches use the GQA question-to-object annotations to test grounding during training.

## Models

| Package | Learned weights | Runtime |
|---|---|---|
| `vjepa21-grounded-fusion` | Bidirectional fusion head and RoBERTa layers 10–11 | PyTorch |
| `dinov3-grounded-fusion` | Bidirectional fusion head and RoBERTa layers 10–11 | PyTorch |
| `qwen3.5-4b-gqa-answer-lora` | Rank-8 language LoRA trained on short answers | MLX or PEFT |
| `qwen3.5-4b-gqa-grounded-lora` | Rank-8 language LoRA trained on short answers and object boxes | MLX or PEFT |

The fusion head compares word-to-patch attention with the area of overlap between an annotated object box and a 24 × 24 patch grid. Qwen receives a separate localization prompt and learns to generate the coordinates of a marked object. Both Qwen adapters use the same 25,000 questions in the same order, initial weights and 3,125 updates. The grounded run adds 20,318 localization tasks at loss weight 0.1. At inference, the only inputs are the photograph and question.

## GQA balanced test-dev

Exact-match accuracy on 12,578 questions. The spatial subset contains 2,485 questions.

| Model | Overall | Spatial |
|---|---:|---:|
| V-JEPA 2.1 grounded fusion, tuned text | 56.02% | 68.09% |
| DINOv3 grounded fusion, tuned text | 57.26% | 68.89% |
| Qwen3.5-4B baseline | 60.07% | 70.99% |
| Qwen3.5-9B baseline | 60.26% | 71.11% |
| Qwen3.5-4B answer-only LoRA | 66.19% | 75.94% |
| Qwen3.5-4B grounded LoRA | 66.42% | 76.18% |

The grounded Qwen adapter answered 8,354 questions correctly, 28 more than the answer-only adapter. The two adapted rows use native BF16 inference. The two baseline rows use Ollama Q4_K_M. Correctness indicators, scores for additional fusion stages and the paired comparison are in [results](results/README.md).

## What’sUp A+B, same-axis evaluation

Each of 820 photographs has two questions about opposite spatial relations. There are 820 positive and 820 negative reference answers, so balanced accuracy equals ordinary accuracy. The table uses the audited primary labels.

| Model | Correct / 1,640 | Balanced accuracy |
|---|---:|---:|
| V-JEPA 2.1 continued patch fusion | 818 | 49.88% |
| DINOv3 patch fusion | 919 | 56.04% |
| V-JEPA 2.1 grounded fusion, tuned text | 1,104 | 67.32% |
| DINOv3 grounded fusion, tuned text | 1,199 | 73.11% |
| Qwen3.5-4B baseline (Ollama) | 1,632 | 99.51% |
| Qwen3.5-9B baseline (Ollama) | 1,627 | 99.21% |
| Qwen3.5-4B answer-only LoRA | 1,610 | 98.17% |
| Qwen3.5-4B grounded LoRA | 1,612 | 98.29% |

Both LoRA models answered all 820 positive questions correctly. Grounding added two correct negative answers. The difference was +0.12 percentage points (95% paired quartet-bootstrap interval −0.43 to +0.67). An additional unadapted 4B run in the native BF16 runtime scored 1,634/1,640 (99.63%). The two Ollama rows are the project baselines. [Question-level results and class counts](results/README.md)

## Run a model

Use Python 3.12. Install the fusion and Qwen dependencies into separate environments because their evaluated runtimes use different Transformers versions. The Qwen MLX commands run on Apple silicon. The fusion runtime supports CPU, MPS and CUDA.

```sh
python3.12 -m venv .venv-fusion
.venv-fusion/bin/python -m pip install '.[fusion]'
python3.12 -m venv .venv-qwen
.venv-qwen/bin/python -m pip install '.[qwen]'
```

Keep each complete trained-model folder together. The examples use the `huggingface` directory beside this code folder. Set the model paths to your local copies if they are elsewhere. The fusion packages use the original pinned RoBERTa and visual backbones. The DINOv3 backbone is distributed through Meta’s gated model repository. The V-JEPA visual checkpoint and source can be prepared with `python -m spatial_vqa.fusion.prepare_jepa` in the fusion environment. Qwen uses the original BF16 4B base. Each model card gives its exact base revision and offline path options.

```sh
.venv-fusion/bin/python -m spatial_vqa.predict --model-dir ../huggingface/dinov3-grounded-fusion --image photo.jpg --question "What is to the left of the bicycle?"
.venv-qwen/bin/python -m spatial_vqa.predict --model-dir ../huggingface/qwen3.5-4b-gqa-grounded-lora --base-dir models/Qwen3.5-4B --image photo.jpg --question "What is to the left of the bicycle?"
```

For the interactive demonstration, open the local address printed by the following command. It loads one model and accepts a JPEG or PNG and a question.

```sh
.venv-qwen/bin/python -m spatial_vqa.demo --model-dir ../huggingface/qwen3.5-4b-gqa-grounded-lora --base-dir models/Qwen3.5-4B
```

## Prepare, train and evaluate

The [research workflow](research/README.md) covers raw annotations, question orders, visual feature extraction, fusion training and matched Qwen adapter training. Obtain the original image and annotation files from [Stanford GQA](https://cs.stanford.edu/people/dorarad/gqa/download.html) and [What’sUp](https://github.com/amitakamath/whatsup_vlms).

Prepare a manifest and run one model. The path supplied to `--images` must use the same layout in both commands. Predictions are committed one question at a time. Repeating the run command resumes from committed rows.

```sh
.venv-fusion/bin/python -m research.prepare gqa --split testdev --questions data/gqa/questions --images data/gqa/images --output manifests/gqa.jsonl
.venv-fusion/bin/python -m spatial_vqa.evaluate run --dataset gqa --manifest manifests/gqa.jsonl --images data/gqa/images --model-dir ../huggingface/dinov3-grounded-fusion --database runs/dino-gqa.sqlite

.venv-qwen/bin/python -m research.prepare whatsup --mode same-axis --annotations data/whatsup/annotations --images data/whatsup/images --output manifests/whatsup.jsonl
.venv-qwen/bin/python -m spatial_vqa.evaluate run --dataset whatsup --manifest manifests/whatsup.jsonl --images data/whatsup/images --model-dir ../huggingface/qwen3.5-4b-gqa-grounded-lora --base-dir models/Qwen3.5-4B --database runs/qwen-whatsup.sqlite
.venv-qwen/bin/python -m spatial_vqa.evaluate score --dataset whatsup --manifest manifests/whatsup.jsonl --predictions runs/qwen-whatsup.sqlite
```

The same evaluator supports the installed Ollama baselines through `--ollama qwen3.5:4b` or `--ollama qwen3.5:9b`. Start Ollama locally and use the original model builds. The client checks their digests, sends the original image bytes, uses greedy decoding, and disables thinking. For the project’s What’sUp runtime, enable Flash Attention and Q8_0 KV cache in the Ollama server. Each question starts a fresh conversation.

## Repository layout

| Directory | Contents |
|---|---|
| `spatial_vqa/fusion/` | Visual and text backbones, grounded head, checkpoint loader and inference |
| `spatial_vqa/qwen/` | Native multimodal inference, pinned base and portable PEFT adapters |
| `spatial_vqa/` | Single-image prediction, local demo, benchmark execution and paired analysis |
| `research/` | Dataset preparation, image feature extraction, fusion and LoRA training |
| `results/` | GQA and What’sUp question-level results and model summaries |
| `tests/` | Scoring, data-integrity and comparison checks |

Run the checks from the repository root with `.venv-fusion/bin/python -m unittest discover -s tests -v`.

The demonstration photograph is [Apollo 11 Moonwalk, NASA / Neil Armstrong](https://www.nasa.gov/image-article/apollo-11-moonwalk/).
