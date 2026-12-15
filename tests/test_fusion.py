import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rrf.fusion import RRFConfig, multi_rrf, reciprocal_rank_fusion, score_fusion, sweep_alpha
from src.rrf.schema import RankedItem, ValidationError


def _make_ranking(mapping: dict[str, list[str]]) -> dict[str, list[RankedItem]]:
    return {
        qid: [RankedItem(candidate_id=cid, rank=i, score=float(100 - i)) for i, cid in enumerate(cids, start=1)]
        for qid, cids in mapping.items()
    }


class FusionTests(unittest.TestCase):
    def test_exact_rrf_formula_and_alpha_weighting(self):
        bm25 = _make_ranking({"q1": ["10", "30", "20"]})
        neural = _make_ranking({"q1": ["20", "30", "10"]})

        res_bm25_heavy = reciprocal_rank_fusion(
            bm25, neural, RRFConfig(k=60, alpha=0.75)
        )
        top_ids = [x.candidate_id for x in res_bm25_heavy.rankings["q1"]]
        self.assertEqual(top_ids[0], "10")
        expected = 0.75 / (60 + 1) + 0.25 / (60 + 3)
        self.assertAlmostEqual(res_bm25_heavy.rankings["q1"][0].score, expected, places=10)

        res_neural_heavy = reciprocal_rank_fusion(
            bm25, neural, RRFConfig(k=60, alpha=0.25)
        )
        self.assertEqual(res_neural_heavy.rankings["q1"][0].candidate_id, "20")

    def test_numeric_tie_break_matches_group_protocol(self):
        bm25 = _make_ranking({"5156": ["10", "2"]})
        neural = _make_ranking({"5156": ["2", "10"]})

        res = reciprocal_rank_fusion(bm25, neural, RRFConfig(k=60, alpha=0.5))
        self.assertEqual([x.candidate_id for x in res.rankings["5156"]], ["2", "10"])

    def test_intersect_candidates_handles_100_vs_30_pool(self):
        bm25 = _make_ranking({"q1": ["999", "1", "2"]})
        neural = _make_ranking({"q1": ["1", "2"]})

        res = reciprocal_rank_fusion(
            bm25, neural, RRFConfig(k=60, alpha=0.5, intersect_candidates=True)
        )
        cids = [x.candidate_id for x in res.rankings["q1"]]
        self.assertEqual(cids, ["1", "2"])
        self.assertAlmostEqual(res.rankings["q1"][0].score, 1.0 / 61.0, places=10)

    def test_multi_rrf_3way_fusion(self):
        r1 = _make_ranking({"q1": ["1", "2", "3"]})
        r2 = _make_ranking({"q1": ["2", "1", "3"]})
        r3 = _make_ranking({"q1": ["2", "3", "1"]})
        res = multi_rrf([r1, r2, r3], weights=[1.0, 1.0, 1.0], k=60)
        self.assertEqual([x.candidate_id for x in res.rankings["q1"]], ["2", "1", "3"])

        # Order invariance via math.fsum: permuting input lists yields identical float scores
        res_perm = multi_rrf([r3, r1, r2], weights=[1.0, 1.0, 1.0], k=60)
        self.assertEqual(
            [x.score for x in res.rankings["q1"]],
            [x.score for x in res_perm.rankings["q1"]],
        )

    def test_score_fusion_minmax_and_constant_scores(self):
        bm25 = {
            "q1": [RankedItem("10", 1, 200.0), RankedItem("2", 2, 100.0)],
            "q2": [RankedItem("1", 1, 5.0), RankedItem("2", 2, 5.0)],
        }
        neural = {
            "q1": [RankedItem("2", 1, 0.9), RankedItem("10", 2, 0.1)],
            "q2": [RankedItem("1", 1, 0.8), RankedItem("2", 2, 0.2)],
        }
        res = score_fusion(bm25, neural, alpha=0.75)
        # In q1, bm25 norm gives 10->1.0, 2->0.0; neural gives 10->0.0, 2->1.0
        self.assertEqual(res.rankings["q1"][0].candidate_id, "10")
        self.assertAlmostEqual(res.rankings["q1"][0].score, 0.75, places=10)
        # In q2, bm25 scores are constant -> norm 0.0, so neural decides order
        self.assertEqual(res.rankings["q2"][0].candidate_id, "1")

    def test_sweep_alpha_and_invalid_config(self):
        bm25 = _make_ranking({"q1": ["1", "2"]})
        neural = _make_ranking({"q1": ["2", "1"]})
        self.assertEqual(len(sweep_alpha(bm25, neural, alphas=(0.25, 0.50, 0.75), k=60)), 3)
        self.assertEqual(len(sweep_alpha(bm25, neural, alphas=(0.25, 0.50), method="score")), 2)

        with self.assertRaises(ValidationError):
            RRFConfig(k=0, alpha=0.5)
        with self.assertRaises(ValidationError):
            RRFConfig(k=60, alpha=1.2)


if __name__ == "__main__":
    unittest.main()
