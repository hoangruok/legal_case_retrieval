import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from keller_score_lecardv2_test import score_and_metrics, validate_test_split
from keller_verify_lecardv2_test import metric_row


class TestPaperThreshold(unittest.TestCase):
    def test_relevance_at_least_two_and_no_positive_query(self):
        author = SimpleNamespace(compute_metrics_normal=lambda ranks, labels: {
            'MAP': 0.25, 'P@3': 1 / 6, 'NDCG@3': 0.7, 'NDCG@5': 0.8, 'NDCG@10': 0.9})
        rankings = {'1': {'1': 0.5, '2': 0.9, '3': 0.1}, '2': {'4': 0.4, '5': 0.3}}
        labels = {'1': {'1': 3, '2': 2, '3': 1}, '2': {'4': 1, '5': 0}}
        public, paper = score_and_metrics(rankings, labels, author)
        self.assertEqual(public['MAP'], 0.25)
        self.assertEqual(paper['MAP'], 0.5)
        self.assertAlmostEqual(paper['P@3'], 1 / 3)
        self.assertEqual(paper['NDCG@10'], 0.9)

    def test_rejects_train_or_validation_query_in_test(self):
        manifest = {'train_queries': ['1'], 'validation_queries': ['2']}
        validate_test_split(['3'], manifest)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_test_split(['1'], manifest)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            validate_test_split(['2'], manifest)

    def test_independent_metrics_match_hand_calculation(self):
        labels = {'1': 3, '2': 2}
        author = metric_row(['2', '1'], labels, threshold=False)
        paper = metric_row(['2', '1'], labels, threshold=True)
        self.assertEqual(author['MAP'], 0.5)
        self.assertEqual(paper['MAP'], 1.0)
        self.assertAlmostEqual(author['P@3'], 1 / 3)
        self.assertAlmostEqual(paper['P@3'], 2 / 3)
        ndcg = (2 + 4 / math.log2(3)) / (4 + 2 / math.log2(3))
        self.assertAlmostEqual(paper['NDCG@3'], ndcg)

    def test_no_positive_query_has_zero_map(self):
        row = metric_row(['1', '2'], {'1': 1, '2': 0}, threshold=True)
        self.assertEqual(row['MAP'], 0.0)
        self.assertEqual(row['P@3'], 0.0)


if __name__ == '__main__':
    unittest.main()
