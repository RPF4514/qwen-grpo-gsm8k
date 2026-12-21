import unittest

from src.compare import paired
from src.diagnostics import metrics
from src.final_eval import prediction, test_rows
from src.grpo import score_batch


class Experiment(unittest.TestCase):
    def test_paired_reward(self):
        texts = ["#### 12", "The answer is 12.", "#### 13", "#### 12"]
        batch = dict(ids=["example"] * 4, gold=["12"] * 4,
                     completions=[[{"content": text}] for text in texts],
                     tokens=[[10, 1], [11, 1], [12, 1], [13, 14]], eos=1, limit=2,
                     group_size=4, expected_ids=["example"])
        c, _ = score_batch(**batch, weight=0)
        d, _ = score_batch(**batch, weight=0.1)
        self.assertEqual([r["reward"] for r in c], [1, 1, 0, 0])
        self.assertEqual([r["reward"] for r in d], [1.1, 1, 0.1, 0])
        batch["ids"][0] = "other"
        with self.assertRaises(ValueError):
            score_batch(**batch, weight=0)

    def test_paired_analysis(self):
        row = {"id": "example", "gold": "12"}
        c = prediction(row, "12 apples", 3, False)
        d = prediction(row, "#### 12", 3, False)
        diff = paired([c], [d])
        self.assertEqual(diff["gains_after_parse_failure"], 1)
        self.assertEqual(diff["ci95"], [1, 1])
        unchanged_accuracy = paired([c], [prediction(row, "#### 13", 3, False)])
        self.assertEqual(unchanged_accuracy["difference"], 0)
        self.assertEqual(unchanged_accuracy["format"]["ci95"], [1, 1])
        self.assertEqual(unchanged_accuracy["format"]["gains"], 1)
        with self.assertRaises(ValueError):
            paired([c], [dict(d, id="other")])

    def test_format_breaks_tie(self):
        rows = [dict(id=i, correct=0, format_ok=int(i == 0 and j == 0),
                     reward=0, tokens=8, truncated=False) for i in range(4) for j in range(4)]
        summary = metrics(rows)
        self.assertEqual(summary["answer_tie_rate"], 1)
        self.assertEqual(summary["active_tie_rate"], 1)
        self.assertEqual(summary["combined_tie_rate"], 0.75)
        self.assertEqual(summary["format_only_signal_rate"], 0.25)
        self.assertEqual(summary["all_wrong_with_format_rate"], 0.25)

    def test_official_split(self):
        self.assertEqual(len(test_rows()), 1319)
