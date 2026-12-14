import copy
import hashlib
import json
import math
import random
import unittest

from scripts.evaluate import (
    ROOT,
    evaluate,
    ndcg_at_k,
    query_metrics,
    read_json,
    validate_split,
)


class MetricTests(unittest.TestCase):
    def test_linear_gain_with_hand_calculated_nonideal_ranking(self):
        expected = (1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3))
        self.assertAlmostEqual(ndcg_at_k([1, 3, 0], 2), expected)

    def test_idcg_uses_labels_below_the_cutoff(self):
        self.assertEqual(ndcg_at_k([0, 0, 3], 1), 0)

    def test_zero_idcg_and_fewer_than_k(self):
        self.assertEqual(ndcg_at_k([0, 0], 30), 0)
        self.assertEqual(ndcg_at_k([3, 1], 30), 1)

    def test_ap_and_p5_use_only_label3(self):
        metrics = query_metrics([2, 3, 1, 3, 0])
        self.assertAlmostEqual(metrics["ap"], (1 / 2 + 2 / 4) / 2)
        self.assertEqual(metrics["p@5"], 2 / 5)

    def test_no_binary_relevance(self):
        metrics = query_metrics([2, 1, 0])
        self.assertEqual(metrics["ap"], 0)
        self.assertEqual(metrics["p@5"], 0)
        self.assertEqual(metrics["ndcg@10"], 1)

    def test_p10_uses_a_fixed_denominator(self):
        self.assertEqual(query_metrics([3, 3, 2])["p@10"], 0.2)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.labels = {"-3859": {"2": 3, "10": 0}}
        self.rows = [
            {"query_id": "-3859", "candidate_id": "2", "rank": "1", "score": "0.5"},
            {"query_id": "-3859", "candidate_id": "10", "rank": "2", "score": "0.5"},
        ]

    def test_negative_query_id_and_numeric_tie(self):
        per_query, summary = evaluate(self.rows, self.labels, ["-3859"])
        self.assertEqual(per_query[0]["query_id"], "-3859")
        self.assertEqual(summary["mean_metrics"]["map"], 1)

    def test_lexicographic_tie_order_is_rejected(self):
        self.rows[0]["rank"], self.rows[1]["rank"] = "2", "1"
        with self.assertRaisesRegex(ValueError, "tie rule"):
            evaluate(self.rows, self.labels, ["-3859"])

    def test_missing_or_unjudged_candidate_is_rejected(self):
        unjudged = {
            "query_id": "-3859",
            "candidate_id": "11",
            "rank": "3",
            "score": "0.1",
        }
        for rows in (self.rows[:1], [*self.rows, unjudged]):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, "pool"):
                evaluate(rows, self.labels, ["-3859"])

    def test_duplicate_candidate_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate candidate"):
            evaluate([*self.rows, self.rows[0]], self.labels, ["-3859"])

    def test_nonfinite_scores_are_rejected(self):
        for score in ("nan", "inf", "-inf"):
            self.rows[0]["score"] = score
            with self.subTest(score=score):
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    evaluate(self.rows, self.labels, ["-3859"])

    def test_rank_gap_is_rejected(self):
        self.rows[1]["rank"] = "3"
        with self.assertRaisesRegex(ValueError, "consecutive"):
            evaluate(self.rows, self.labels, ["-3859"])

    def test_score_order_is_rejected(self):
        self.rows[1]["score"] = "0.6"
        with self.assertRaisesRegex(ValueError, "score/numeric"):
            evaluate(self.rows, self.labels, ["-3859"])

    def test_macro_average_includes_queries_without_relevant_candidates(self):
        labels = {**self.labels, "5": {"1": 0}}
        rows = [
            *self.rows,
            {"query_id": "5", "candidate_id": "1", "rank": "1", "score": "1"},
        ]
        _, summary = evaluate(rows, labels, ["-3859", "5"])
        self.assertEqual(summary["mean_metrics"]["map"], 0.5)
        self.assertEqual(summary["queries_without_label3"], ["5"])

    def test_hard_mode_requires_explicit_pool(self):
        with self.assertRaisesRegex(ValueError, "explicit candidate pool"):
            evaluate(self.rows, self.labels, ["-3859"], mode="hard")

    def test_hard_mode_counts_unjudged_as_zero_only_when_declared(self):
        rows = [*self.rows, {
            "query_id": "-3859", "candidate_id": "11", "rank": "3", "score": "0.1",
        }]
        per_query, _ = evaluate(
            rows, self.labels, ["-3859"], mode="hard",
            candidate_pool={"-3859": ["2", "10", "11"]},
        )
        self.assertEqual(per_query[0]["unjudged_count"], 1)
        self.assertEqual(per_query[0]["ap"], 1)

    def test_hard_pool_cannot_drop_labeled_candidates(self):
        with self.assertRaisesRegex(ValueError, "omits labeled"):
            evaluate(self.rows[:1], self.labels, ["-3859"], mode="hard",
                     candidate_pool={"-3859": ["2"]})

    def test_easy_keeps_labeled_candidates_beyond_first_30(self):
        candidate_ids = ["31", "32", "33", *(str(i) for i in range(1, 31))]
        labels = {"5187": {str(i): int(i > 30) * 3 for i in range(1, 34)}}
        rows = [
            {"query_id": "5187", "candidate_id": cid,
             "rank": str(rank), "score": str(-rank)}
            for rank, cid in enumerate(candidate_ids, start=1)
        ]
        per_query, _ = evaluate(rows, labels, ["5187"])
        self.assertEqual(per_query[0]["candidate_count"], 33)
        self.assertEqual(per_query[0]["ndcg@10"], 1)


class SplitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.split = read_json(ROOT / "splits/lecard_split_seed42.json")
        canonical_split = json.dumps(cls.split, sort_keys=True, separators=(",", ":"))
        cls.split_hash = hashlib.sha256(canonical_split.encode("utf-8")).hexdigest()

    def test_fixed_split_matches_documented_seed42_procedure(self):
        self.assertEqual(
            [len(self.split[k]) for k in ("train", "dev", "test")], [64, 16, 27]
        )
        validate_split(self.split, "dev")
        remaining = sorted(
            [qid for ids in self.split.values() for qid in ids if qid != "5156"],
            key=int,
        )
        random.Random(42).shuffle(remaining)
        self.assertEqual(self.split, {
            "dev": ["5156", *remaining[:15]],
            "test": remaining[15:42],
            "train": remaining[42:],
        })
        self.assertEqual(
            self.split_hash,
            "c09e8fdde525267713948eabecbe90e59e3e28f42448846856b6c354bee9d289",
        )

    def test_overlapping_split_is_rejected(self):
        split = copy.deepcopy(self.split)
        split["test"][0] = "5156"
        with self.assertRaisesRegex(ValueError, "overlapping"):
            validate_split(split, "dev")

if __name__ == "__main__":
    unittest.main()
