# Research workflows

The GQA experiments train classifiers on 943,000 balanced questions and Qwen adapters on the same fixed 25,000-question prefix. The supplementary experiment evaluates the trained systems on the 820 controlled A+B photographs from What’sUp. The commands run from the GitHub project directory. Install the data, fusion, or Qwen environment from the main README before running its workflow.

## Prepare GQA

Obtain the balanced question files, the original JPEG images, and the training scene graph from the [Stanford GQA release](https://cs.stanford.edu/people/dorarad/gqa/download.html). Use one image root across all splits. Nested directories are supported. Each required image ID must resolve to exactly one JPEG. Put the three question files together and extract `train_sceneGraphs.json` from the scene graph archive.

```sh
python -m research.prepare gqa --split train --questions data/gqa/questions --images data/gqa/images --scene-graphs data/gqa/train_sceneGraphs.json --output work/gqa/train.jsonl
python -m research.prepare gqa --split validation --questions data/gqa/questions --images data/gqa/images --output work/gqa/validation.jsonl
python -m research.prepare gqa --split testdev --questions data/gqa/questions --images data/gqa/images --output work/gqa/testdev.jsonl
```

| Split | Questions | Images | Spatial questions |
|---|---:|---:|---:|
| Training | 943,000 | 72,140 | 303,693 |
| Validation | 132,062 | 10,234 | 42,762 |
| Test-dev | 12,578 | 398 | 2,485 |

The preparation step verifies the official source hashes, sorts questions by ID, records image paths relative to the image root, and derives spatial membership from the published reasoning operations. The classifier vocabulary contains the 1,833 distinct training answers in lexical order. Training mention boxes come from question annotations and the corresponding training image’s scene graph. Validation and test-dev manifests contain no grounding labels.

## Prepare What’sUp

Obtain the controlled A+B annotations and image archives from the [authors’ repository](https://github.com/amitakamath/whatsup_vlms). Place `controlled_images_dataset.json` and `controlled_clevr_dataset.json` under `data/whatsup/annotations`. Extract the two image directories under `data/whatsup/images`.

```sh
python -m research.prepare whatsup --annotations data/whatsup/annotations --images data/whatsup/images --output work/whatsup/same_axis.jsonl
python -m research.prepare whatsup --mode all-relations --annotations data/whatsup/annotations --images data/whatsup/images --output work/whatsup/all_relations.jsonl
```

The same-axis protocol gives each photograph two opposite judgments, for 820 positives and 820 negatives across 205 quartets. Left, right, front, and behind use the camera viewpoint. On requires support and contact. The instrument description is neutral. Two identified pillow photographs use corrected left/right labels, and `original_official_answer` retains the original label for sensitivity scoring. The four-relation protocol gives each image four judgments and uses the official labels as its primary target.

## Train fusion models

Set the local backbone locations as described in the main README. Build the feature cache once per encoder. One 576 × 768 FP32 representation occupies approximately 1.69 MiB per image. Each complete representation for the 82,772 GQA images requires approximately 137 GiB. The V-JEPA visual-tuning stage uses an additional cache of the same size.

```sh
python -m research.cache_fusion --family dinov3 --manifests work/gqa/train.jsonl work/gqa/validation.jsonl work/gqa/testdev.jsonl --images data/gqa/images --output work/cache/dinov3
python -m research.cache_fusion --family vjepa21 --prefix --manifests work/gqa/train.jsonl work/gqa/validation.jsonl work/gqa/testdev.jsonl --images data/gqa/images --output work/cache/vjepa21
```

The final patch cache contains the original, normalized output of the frozen visual encoder. The additional V-JEPA cache captures the output of the tenth block before the last two blocks. Cached arrays retain the spatial order of the 24 × 24 patch grid. The cache builder resumes at the last completed write.

| Stage | Visual input | Trained parameters | Parent |
|---|---|---|---|
| `question-only` | Question alone | Question classifier | Fresh |
| `pooled` | Globally averaged image patches | Fusion head | Fresh |
| `patch` | All 576 patches | Fusion head | Fresh |
| `continued-patch` | All 576 patches | Fusion head | Patch epoch 3 |
| `vision-tuned` | V-JEPA output before its last two blocks | Fusion head, last two image blocks and output normalization | Patch epoch 3 |
| `grounded` | All 576 patches and grid coordinates | Grounded fusion head | Fresh |
| `grounded-tuned` | All 576 patches and grid coordinates | Grounded head and RoBERTa layers 10–11 | Grounded epoch 3 |

```sh
python -m research.train_fusion train --family dinov3 --stage grounded --cache work/cache/dinov3 --train work/gqa/train.jsonl --validation work/gqa/validation.jsonl --output work/runs/dino_grounded
python -m research.train_fusion train --family dinov3 --stage grounded-tuned --parent work/runs/dino_grounded/epoch-3 --cache work/cache/dinov3 --train work/gqa/train.jsonl --validation work/gqa/validation.jsonl --output work/runs/dino_grounded_tuned
python -m research.train_fusion evaluate --family dinov3 --stage grounded-tuned --checkpoint work/runs/dino_grounded_tuned/epoch-3 --cache work/cache/dinov3 --manifest work/gqa/testdev.jsonl --output work/predictions/dino_testdev.jsonl
```

Use the same commands with `vjepa21` and the corresponding cache for the V-JEPA experiments. Supply the epoch identified in the run’s `selection.json` to test-dev evaluation. Each `grounded-tuned` epoch folder also loads directly with `spatial-vqa --model-dir` for raw-image inference. Each training stage processes three epochs at effective batch 64, with 14,735 optimizer updates per epoch. AdamW uses 2,211 warmup updates and a continuous cosine schedule. Each grounded head uses its visual family’s original parameter initialization order. Fresh heads use a peak rate of 0.0003. Continuation heads use 0.0001, and the tuned encoder suffix uses 0.00001. The training entry point computes RoBERTa features in each batch and accepts `mps`, `cpu`, or `cuda`. Rerunning the same command with the same output directory restores model, optimizer, scheduler, training cursor, and PyTorch RNG state.

The grounded objective sums answer cross-entropy and 0.1 times the box-supervision loss for each question. Question mentions align to RoBERTa tokens using character offsets. The target for a mention allocates probability in proportion to box–patch intersection area. The loss uses first-block question-to-image attention averaged over heads and the mention’s tokens. Questions with several valid mentions average their grounding losses; each question still contributes an answer loss.

## Train Qwen LoRA adapters

Use the Qwen environment on an Apple Silicon Mac. The training examples use the original RGB photographs. The fixed 25,000-question order is shared across the two objectives. The grounded variant adds 20,318 tasks asking the model to locate one marked question phrase and output a normalized box. Coordinates use integer `[xmin, ymin, xmax, ymax]` on a 0–1000 scale.

```sh
python -m research.train_qwen init --base models/Qwen3.5-4B --output work/qwen/shared
python -m research.train_qwen train --objective answer-only --base models/Qwen3.5-4B --initial work/qwen/shared/initial --train work/gqa/train.jsonl --validation work/gqa/validation.jsonl --images data/gqa/images --output work/qwen/answer_only
python -m research.train_qwen train --objective grounded --base models/Qwen3.5-4B --initial work/qwen/shared/initial --train work/gqa/train.jsonl --validation work/gqa/validation.jsonl --images data/gqa/images --output work/qwen/grounded
```

Each run starts with the same zero-step adapter, optimizer, and RNG state. The base and vision tower remain frozen. Rank-8 FP32 adapters train on the language attention projections for 3,125 updates with eight original questions per update. Answer cross-entropy has weight 1 and auxiliary box-completion cross-entropy has weight 0.1. Each task averages cross-entropy over supervised answer tokens, including EOS. Task gradients are summed and divided by the number of original questions. AdamW reaches its 0.0001 peak rate at update 100 and holds it for the remaining updates. Gradient norm clipping is 1. The trainer checkpoints computations for input sequences longer than 768 tokens.

Each run validates answer cross-entropy on the 512 saved validation questions and exports the final adapter in PEFT safetensors format. Intermediate checkpoints include numerical MLX, NumPy, and Python RNG states, optimizer tensors, and the order cursor. To resume, repeat the same training command with the same output directory. Use the project’s generation and scoring commands to evaluate answer accuracy from the exported adapter.
