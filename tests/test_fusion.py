import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rrf.fusion import RRFConfig, reciprocal_rank_fusion, sweep_alpha
from src.rrf.schema import RankedItem, ValidationError


def _make_ranking(mapping: dict[str, list[str]]) -> dict[str, list[RankedItem]]:
    return {
        qid: [RankedItem(candidate_id=cid, rank=i) for i, cid in enumerate(cids, start=1)]
        for qid, cids in mapping.items()
    }


class FusionTests(unittest.TestCase):
    def test_exact_rrf_formula_and_alpha_weighting(self):
        # c1: rank 1 in BM25, rank 3 in Neural
        # c2: rank 3 in BM25, rank 1 in Neural
        # c3: rank 2 in BM25, rank 2 in Neural
        bm25 = _make_ranking({"q1": ["c1", "c3", "c2"]})
        neural = _make_ranking({"q1": ["c2", "c3", "c1"]})

        # alpha = 0.75 favors BM25 -> c1 should be #1
        res_bm25_heavy = reciprocal_rank_fusion(
            bm25, neural, RRFConfig(k=60, alpha=0.75)
        )
        top_ids = [x.candidate_id for x in res_bm25_heavy.rankings["q1"]]
        self.assertEqual(top_ids[0], "c1")
        expected_c1 = 0.75 / (60 + 1) + 0.25 / (60 + 3)
        self.assertAlmostEqual(res_bm25_heavy.rankings["q1"][0].score, expected_c1, places=10)

        # alpha = 0.25 favors Neural -> c2 should be #1
        res_neural_heavy = reciprocal_rank_fusion(
            bm25, neural, RRFConfig(k=60, alpha=0.25)
        )
        self.assertEqual(res_neural_heavy.rankings["q1"][0].candidate_id, "c2")

    def test_intersect_candidates_handles_100_vs_30_pool(self):
        # BM25 has extra candidate "extra1" at rank 1, neural only has c2, c1
        bm25 = _make_ranking({"q1": ["extra1", "c1", "c2"]})
        neural = _make_ranking({"q1": ["c1", "c2"]})

        res = reciprocal_rank_fusion(
            bm25, neural, RRFConfig(k=60, alpha=0.5, intersect_candidates=True)
        )
        cids = [x.candidate_id for x in res.rankings["q1"]]
        self.assertEqual(cids, ["c1", "c2"])
        # After intersecting, c1 is rank 1 in both -> score = 1/(60+1)
        self.assertAlmostEqual(res.rankings["q1"][0].score, 1.0 / 61.0, places=10)

    def test_sweep_alpha_and_invalid_config(self):
        bm25 = _make_ranking({"q1": ["c1", "c2"]})
        neural = _make_ranking({"q1": ["c2", "c1"]})
        results = sweep_alpha(bm25, neural, alphas=(0.25, 0.50, 0.75), k=60)
        self.assertEqual(len(results), 3)

        with self.assertRaises(ValidationError):
            RRFConfig(k=0, alpha=0.5)
        with self.assertRaises(ValidationError):
            RRFConfig(k=60, alpha=1.2)


if __name__ == "__main__":
    unittest.main()
