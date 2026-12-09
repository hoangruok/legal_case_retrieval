import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rrf.metrics import evaluate_rankings, format_markdown_table
from src.rrf.schema import RankedItem


class MetricsTests(unittest.TestCase):
    def test_perfect_ranking_gets_one_on_all_metrics(self):
        labels = {"q1": {"c1": 3, "c2": 2, "c3": 1, "c4": 0}}
        rankings = {
            "q1": [
                RankedItem("c1", 1),
                RankedItem("c2", 2),
                RankedItem("c3", 3),
                RankedItem("c4", 4),
            ]
        }
        res = evaluate_rankings(rankings, labels, method="Perfect", mode="easy")
        self.assertAlmostEqual(res.ndcg_10, 1.0, places=6)
        self.assertAlmostEqual(res.ndcg_30, 1.0, places=6)
        self.assertAlmostEqual(res.map_score, 1.0, places=6)
        self.assertAlmostEqual(res.p_5, 1.0 / 5.0, places=6)

    def test_easy_vs_hard_with_unlabeled_candidates(self):
        labels = {"q1": {"c1": 3, "c2": 2}}
        # Unlabeled candidate "u1" sits at rank 1
        rankings = {
            "q1": [
                RankedItem("u1", 1),
                RankedItem("c1", 2),
                RankedItem("c2", 3),
            ]
        }
        easy = evaluate_rankings(rankings, labels, method="M", mode="easy")
        hard = evaluate_rankings(rankings, labels, method="M", mode="hard")

        # In easy mode, u1 is ignored so ranking is [c1, c2] -> ideal
        self.assertAlmostEqual(easy.ndcg_10, 1.0, places=6)
        self.assertAlmostEqual(easy.map_score, 1.0, places=6)

        # In hard mode, u1 is treated as 0 at rank 1 -> lower NDCG and AP = 0.5
        self.assertLess(hard.ndcg_10, 1.0)
        self.assertAlmostEqual(hard.map_score, 0.5, places=6)

        table = format_markdown_table([easy, hard])
        self.assertIn("| M | easy |", table)
        self.assertIn("| M | hard |", table)


if __name__ == "__main__":
    unittest.main()
