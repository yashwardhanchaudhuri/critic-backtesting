import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from Method.backtesting.symmetric_source_holdout import build_inventory, load_manifest, metrics, score_holdout
from prompt_helpers import synthetic_prompt_defaults


class FakeJudge:
    def __init__(self, response):
        self.response = response
        self.prompts = []

    def complete(self, system, user, **kwargs):
        self.prompts.append((system, user))
        return json.dumps(self.response)


class BacktestingTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(synthetic_prompt_defaults())

    def test_held_out_text_never_enters_inventory_prompt(self):
        judge = FakeJudge({"concerns": [{"id": "C001", "concern": "Missing control"}]})
        inventory = build_inventory(judge, "p1", "Synthetic paper", "candidate", {
            "candidate": "HELD_OUT_SECRET_SENTINEL", "other": "OTHER_SOURCE_SENTINEL",
        })
        self.assertNotIn("HELD_OUT_SECRET_SENTINEL", judge.prompts[0][1])
        self.assertIn("OTHER_SOURCE_SENTINEL", judge.prompts[0][1])
        self.assertEqual(inventory["blinded_contributor_count"], 1)

    def test_duplicate_judgment_cannot_change_the_denominator(self):
        judge = FakeJudge({"rows": [{"id": "C001", "label": "CAUGHT"}] * 2})
        with self.assertRaises(ValueError):
            score_holdout(judge, {"concerns": [{"id": "C001"}]}, "candidate")

    def test_coverage_preserves_partial_credit(self):
        scores = metrics([{"label": value} for value in ("CAUGHT", "PARTIAL", "MISSED")])
        self.assertAlmostEqual(scores["strict"], 1 / 3)
        self.assertAlmostEqual(scores["hit"], 2 / 3)
        self.assertAlmostEqual(scores["weighted"], 0.5)

    def test_empty_inventory_cannot_be_scored(self):
        with self.assertRaises(ValueError):
            metrics([])

    def test_unpaired_or_duplicate_papers_fail_before_provider_setup(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "source.txt").write_text("Synthetic concern")
            paper = {"paper_id": "p1", "sources": {"A": "source.txt", "B": "source.txt"}}
            path = root / "manifest.json"
            path.write_text(json.dumps({"papers": [paper, paper]}))
            with self.assertRaises(ValueError):
                load_manifest(path)
            path.write_text(json.dumps({"papers": [paper, {"paper_id": "p2", "sources": {"A": "source.txt", "C": "source.txt"}}]}))
            with self.assertRaises(ValueError):
                load_manifest(path)

    def test_missing_source_fails_before_output_is_created(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "manifest.json"
            path.write_text(json.dumps({"papers": [{"paper_id": "p1", "sources": {"A": "missing.txt", "B": "missing2.txt"}}]}))
            with self.assertRaises(FileNotFoundError):
                load_manifest(path)


if __name__ == "__main__":
    unittest.main()
