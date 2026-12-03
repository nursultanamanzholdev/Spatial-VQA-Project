import csv
import unittest
from collections import Counter
from pathlib import Path

from spatial_vqa.analysis import compare


ROOT = Path(__file__).resolve().parents[1] / "results"


class PublishedResultsTest(unittest.TestCase):
    def test_counts_match_gqa_ledger(self):
        with (ROOT/"gqa_metrics.csv").open() as source:
            results = list(csv.DictReader(source))
        with (ROOT/"gqa_correctness.csv").open() as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(len(rows), 12578)
        self.assertEqual(len({r["qid"] for r in rows}), len(rows))
        self.assertEqual(len({r["image_id"] for r in rows}), 398)
        for entry in results:
            key = entry["model"]
            self.assertEqual(sum(int(r[key]) for r in rows), int(entry["correct"]))
            self.assertEqual(sum(int(r[key])*int(r["is_spatial"]) for r in rows), int(entry["spatial_correct"]))

    def test_primary_gqa_contrast(self):
        result = compare(ROOT/"gqa_correctness.csv", "qwen35-4b-grounded-lora", "qwen35-4b-answer-lora")
        self.assertAlmostEqual(result["difference_percentage_points"], 100*28/12578)
        self.assertEqual(result["clusters"], 398)

    def test_whatsup_results_match_question_ledger(self):
        with (ROOT / "whatsup_correctness.csv").open() as source:
            reader = csv.DictReader(source)
            model_ids = set(reader.fieldnames) - {
                "qid", "image_id", "is_spatial", "quartet_id", "subset", "positive_class"
            }
            rows = list(reader)
        self.assertEqual(len(rows), 1640)
        self.assertEqual(len({r["qid"] for r in rows}), len(rows))
        self.assertEqual(Counter(r["positive_class"] for r in rows), {"1": 820, "0": 820})
        self.assertEqual(len({r["image_id"] for r in rows}), 820)
        self.assertEqual(len({r["quartet_id"] for r in rows}), 205)
        with (ROOT / "whatsup_metrics.csv").open() as source:
            summaries = list(csv.DictReader(source))
        self.assertEqual({r["model"] for r in summaries}, model_ids)
        self.assertEqual(len(summaries), len(model_ids))
        for summary in summaries:
            model = summary["model"]
            with self.subTest(model=model):
                self.assertTrue(all(r[model] in {"0", "1"} for r in rows))
                recalls = []
                correct = 0
                for value, label in [("1", "positive"), ("0", "negative")]:
                    subset = [r for r in rows if r["positive_class"] == value]
                    hits = sum(int(r[model]) for r in subset)
                    self.assertEqual(int(summary[f"{label}_questions"]), len(subset))
                    self.assertEqual(int(summary[f"{label}_correct"]), hits)
                    recalls.append(hits / len(subset))
                    correct += hits
                self.assertEqual(int(summary["questions"]), len(rows))
                self.assertEqual(int(summary["correct"]), correct)
                self.assertEqual(summary["balanced_accuracy_percent"], f"{50 * sum(recalls):.2f}")

    def test_whatsup_readme_and_fusion_scores_match_summary(self):
        with (ROOT / "whatsup_metrics.csv").open() as source:
            scores = {r["model"]: r for r in csv.DictReader(source)}
        section = (ROOT.parent / "README.md").read_text().split("## What’sUp A+B, same-axis evaluation", 1)[1].split("\n## ", 1)[0]
        labels = {
            "vjepa21-continued-patch-fusion": "V-JEPA 2.1 continued patch fusion",
            "dinov3-patch-fusion": "DINOv3 patch fusion",
            "vjepa21-grounded-tuned-text": "V-JEPA 2.1 grounded fusion, tuned text",
            "dinov3-grounded-tuned-text": "DINOv3 grounded fusion, tuned text",
            "qwen35-4b-base": "Qwen3.5-4B baseline (Ollama)",
            "qwen35-9b-base": "Qwen3.5-9B baseline (Ollama)",
            "qwen35-4b-answer-lora": "Qwen3.5-4B answer-only LoRA",
            "qwen35-4b-grounded-lora": "Qwen3.5-4B grounded LoRA",
        }
        for model, label in labels.items():
            row = scores[model]
            self.assertIn(f"| {label} | {int(row['correct']):,} | {row['balanced_accuracy_percent']}% |", section)
        control = scores["qwen35-4b-native-bf16"]
        self.assertIn(f"{int(control['correct']):,}/{int(control['questions']):,} ({control['balanced_accuracy_percent']}%)", section)
        with (ROOT / "whatsup_fusion.csv").open() as source:
            for row in csv.DictReader(source):
                self.assertEqual(row, {key: scores[row["model"]][key] for key in row})


if __name__ == "__main__":
    unittest.main()
