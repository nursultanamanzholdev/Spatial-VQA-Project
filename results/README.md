# Evaluation records

| File | Unit | Contents |
|---|---|---|
| `gqa_correctness.csv` | GQA test-dev question | Exact-match indicator for each evaluated system, image ID, spatial membership and relation |
| `gqa_metrics.csv` | GQA system | Overall and spatial-subset question counts and accuracy |
| [whatsup_metrics.csv](whatsup_metrics.csv) | What’sUp system | Same-axis A+B scores, total correct and correct counts for each answer class |
| [whatsup_correctness.csv](whatsup_correctness.csv) | What’sUp question | Correctness for each listed system, image, quartet, subset and primary answer class |
| `whatsup_fusion.csv` | Fusion system | The four fusion rows of the same-axis summary |

GQA test-dev contains 12,578 questions on 398 images, including 2,485 spatial questions. Each released per-question indicator is 1 for a correct exact-match answer and 0 otherwise.

The controlled What’sUp same-axis protocol uses 820 images arranged in 205 quartets. It asks one positive and one negative question per image. Balanced accuracy is the mean of positive and negative recall. Invalid answers count as incorrect. The primary labels include the frozen left/right correction for two pillow images. The earlier four-question-per-image experiment used 3,280 judgments and a different class balance.

The V-JEPA patch comparison uses the continued patch-fusion checkpoint. The DINO patch comparison uses the original patch-fusion checkpoint. In the Qwen results, `qwen35-4b-base` and `qwen35-9b-base` identify the Ollama baselines. `qwen35-4b-native-bf16` identifies the additional runtime control. The two 4B LoRA adapters use native BF16 inference.

## Paired comparisons

Use the first model name followed by the second. The command returns their accuracy difference in percentage points and a 95% percentile interval from 2,000 paired resamples at seed 17. GQA resamples images. What’sUp resamples quartets separately within each controlled subset.

```sh
python -m spatial_vqa.analysis results/gqa_correctness.csv qwen35-4b-grounded-lora qwen35-4b-answer-lora
python -m spatial_vqa.analysis results/gqa_correctness.csv qwen35-4b-grounded-lora qwen35-4b-answer-lora --spatial-only
python -m spatial_vqa.analysis results/whatsup_correctness.csv qwen35-4b-grounded-lora qwen35-4b-answer-lora
```

To compare two new What’sUp runs, align their predictions by question ID, then run the same paired comparison.

```sh
python -m spatial_vqa.ledger --dataset whatsup --manifest manifests/whatsup.jsonl --model first runs/first.sqlite --model second runs/second.sqlite --output runs/paired.csv
python -m spatial_vqa.analysis runs/paired.csv first second
```
