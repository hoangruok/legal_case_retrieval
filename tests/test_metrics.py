import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate import evaluate as official_evaluate
from src.rrf.fusion import RRFConfig, reciprocal_rank_fusion
from src.rrf.metrics import (
    evaluate_rankings,
    format_markdown_table,
    paired_permutation_test,
)
from src.rrf.schema import RankedItem, save_rankings_csv


class MetricsTests(unittest.TestCase):
    def test_perfect_ranking_gets_one_on_all_metrics(self):
        labels = {"5156": {"1": 3, "2": 2, "3": 1, "4": 0}}
        rankings = {
            "5156": [
                RankedItem("1", 1, 0.9),
                RankedItem("2", 2, 0.8),
                RankedItem("3", 3, 0.7),
                RankedItem("4", 4, 0.6),
            ]
        }
        res = evaluate_rankings(rankings, labels, method="Perfect", mode="easy")
        self.assertAlmostEqual(res.ndcg_10, 1.0, places=6)
        self.assertAlmostEqual(res.ndcg_30, 1.0, places=6)
        self.assertAlmostEqual(res.map_score, 1.0, places=6)
        self.assertAlmostEqual(res.p_5, 1.0 / 5.0, places=6)

    def test_easy_vs_hard_with_unlabeled_candidates(self):
        labels = {"5156": {"1": 3, "2": 2}}
        rankings = {
            "5156": [
                RankedItem("99", 1, 0.9),
                RankedItem("1", 2, 0.8),
                RankedItem("2", 3, 0.7),
            ]
        }
        easy = evaluate_rankings(rankings, labels, method="M", mode="easy")
        hard = evaluate_rankings(rankings, labels, method="M", mode="hard")

        self.assertAlmostEqual(easy.ndcg_10, 1.0, places=6)
        self.assertAlmostEqual(easy.map_score, 1.0, places=6)
        self.assertLess(hard.ndcg_10, 1.0)
        self.assertAlmostEqual(hard.map_score, 0.5, places=6)

        table = format_markdown_table([easy, hard])
        self.assertIn("| M | easy |", table)
        self.assertIn("| M | hard |", table)

    def test_paired_permutation_test_identical_and_different(self):
        identical = paired_permutation_test([0.8, 0.7, 0.9], [0.8, 0.7, 0.9], n_resamples=500, seed=42)
        self.assertAlmostEqual(identical.mean_diff, 0.0, places=12)
        self.assertAlmostEqual(identical.p_value, 1.0, places=12)

        a = [0.9, 0.92, 0.88, 0.95, 0.91, 0.89, 0.93, 0.94]
        b = [0.6, 0.61, 0.59, 0.62, 0.60, 0.58, 0.61, 0.60]
        diff = paired_permutation_test(a, b, n_resamples=2000, seed=42)
        self.assertGreater(diff.mean_diff, 0.25)
        self.assertLess(diff.p_value, 0.05)
        self.assertGreater(diff.ci95_low, 0.2)

    def test_zero_error_against_official_scripts_evaluate(self):
        labels = {
            "5156": {"10": 3, "2": 2, "30": 3, "4": 1, "5": 0},
            "-3859": {"101": 2, "102": 1, "103": 0},
        }
        bm25 = {
            "5156": [
                RankedItem("10", 1, 10.0),
                RankedItem("2", 2, 8.0),
                RankedItem("30", 3, 6.0),
                RankedItem("4", 4, 4.0),
                RankedItem("5", 5, 2.0),
            ],
            "-3859": [
                RankedItem("102", 1, 5.0),
                RankedItem("101", 2, 4.0),
                RankedItem("103", 3, 3.0),
            ],
        }
        neural = {
            "5156": [
                RankedItem("2", 1, 0.9),
                RankedItem("10", 2, 0.8),
                RankedItem("4", 3, 0.7),
                RankedItem("30", 4, 0.6),
                RankedItem("5", 5, 0.5),
            ],
            "-3859": [
                RankedItem("101", 1, 0.9),
                RankedItem("102", 2, 0.8),
                RankedItem("103", 3, 0.1),
            ],
        }

        rrf_res = reciprocal_rank_fusion(
            bm25, neural, RRFConfig(k=60, alpha=0.5), query_ids=["5156", "-3859"]
        )
        local_summary = evaluate_rankings(
            rrf_res.rankings, labels, method="RRF", query_ids=["5156", "-3859"], mode="easy"
        )

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "ranking.csv"
            save_rankings_csv(rrf_res.rankings, csv_path)
            with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))

        _, official_summary = official_evaluate(
            rows, labels, ["5156", "-3859"], mode="easy"
        )
        official_means = official_summary["mean_metrics"]
        self.assertAlmostEqual(local_summary.ndcg_10, official_means["ndcg@10"], places=12)
        self.assertAlmostEqual(local_summary.ndcg_20, official_means["ndcg@20"], places=12)
        self.assertAlmostEqual(local_summary.ndcg_30, official_means["ndcg@30"], places=12)
        self.assertAlmostEqual(local_summary.p_5, official_means["p@5"], places=12)
        self.assertAlmostEqual(local_summary.p_10, official_means["p@10"], places=12)
        self.assertAlmostEqual(local_summary.map_score, official_means["map"], places=12)


if __name__ == "__main__":
    unittest.main()
