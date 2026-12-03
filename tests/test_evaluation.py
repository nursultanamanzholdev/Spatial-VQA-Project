import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from spatial_vqa.evaluate import bind_database, external_predictions, image_path, read_manifest, score
from spatial_vqa.predict import answer


class ScoringTest(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(qid="01", image_id="image1", image_path="a.jpg", question="Is the cup on the book?",
                 answer="yes", original_official_answer="no", is_spatial=True, quartet_id="A1"),
            dict(qid="02", image_id="image1", image_path="a.jpg", question="Is the cup under the book?",
                 answer="no", original_official_answer="yes", is_spatial=True, quartet_id="A1")
        ]

    def test_invalid_is_in_denominator(self):
        p = {"01": (" YES ", True), "02": ("no.", True)}
        result = score(self.rows, p, "whatsup")
        self.assertEqual((result["accuracy"], result["balanced_accuracy"], result["invalid"]), (0.5, 0.5, 1))
        self.assertEqual(result["all_per_image"], 0)
        self.assertEqual(score(self.rows, p, "whatsup", "original_official_answer")["correct"], 0)

    def test_exact_match_and_missing_records(self):
        p = {"01": ("YES", True), "02": ("no", False)}
        self.assertEqual(score(self.rows, p, "gqa")["correct"], 0)
        with self.assertRaises(ValueError):
            score(self.rows, {"01": ("yes", True)}, "gqa")

    def test_cli_model_receives_only_image_and_question(self):
        class Model:
            def generate(self, image, prompt, max_tokens):
                self.seen = (prompt, max_tokens)
                return "yes", True

        with tempfile.TemporaryDirectory() as folder:
            photo = Path(folder, "photo.jpg")
            photo.touch()
            model = Model()
            response = answer(("generative", model), photo, self.rows[0]["question"], True)
            self.assertEqual(response, ("yes", True))
            self.assertEqual(model.seen[1], 16)
            self.assertNotIn("A1", model.seen[0])
            self.assertIn(self.rows[0]["question"], model.seen[0])

    def test_database_identity_and_export(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "predictions.sqlite")
            db = sqlite3.connect(path)
            try:
                bind_database(db, {"model": "one"})
                bind_database(db, {"model": "one"})
                with self.assertRaises(ValueError):
                    bind_database(db, {"model": "two"})
                with db:
                    db.execute("INSERT INTO predictions VALUES (0, '01','image','yes',1)")
            finally:
                db.close()
            self.assertEqual(external_predictions(path), {"01": ("yes", True)})

    def test_duplicate_ids_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            path = root/"rows.jsonl"
            path.write_text((json.dumps(self.rows[0])+"\n")*2)
            with self.assertRaises(ValueError):
                read_manifest(path)
            with self.assertRaises(ValueError):
                image_path(root, str(path))
            self.assertEqual(image_path(root, "rows.jsonl"), path)


if __name__ == "__main__":
    unittest.main()
