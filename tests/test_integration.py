import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_demo import main as build_demo_main
from scripts.evaluate import evaluate as official_evaluate
from scripts.run_multi_rrf import main as run_multi_main
from scripts.run_rrf_eval import main as run_eval_main
from src.rrf.schema import load_candidate_pools, load_split_ids


class IntegrationTests(unittest.TestCase):
    def test_end_to_end_eval_and_demo_on_dev16_split_with_manifest(self):
        split_path = ROOT / "splits" / "lecard_split_seed42.json"
        manifest_path = ROOT / "splits" / "lecard_candidate_pools.json"
        dev_ids = load_split_ids(split_path, "dev")
        easy_pools = load_candidate_pools(manifest_path, "easy")
        self.assertEqual(len(dev_ids), 16)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            labels_json = tmp_dir / "labels.json"
            out_dir = tmp_dir / "rrf_out"
            demo_html = tmp_dir / "demo" / "index.html"

            # Synthetic labels over the real dev16 easy candidate pool (483 pairs)
            labels_payload = {}
            for qid in dev_ids:
                cids = easy_pools[qid]
                labels_payload[qid] = {
                    cid: (3 if i < 5 else (2 if i < 15 else 1))
                    for i, cid in enumerate(cids)
                }
            labels_json.write_text(json.dumps(labels_payload), encoding="utf-8")

            bm25_path = ROOT / "results/bm25/train64/dev16/easy/ranking.csv"
            keller_path = ROOT / "results/KELLER/dev16_scores_step80.csv"

            rc = run_eval_main(
                [
                    "--bm25", str(bm25_path),
                    "--neural", str(keller_path),
                    "--labels", str(labels_json),
                    "--split-file", str(split_path),
                    "--manifest", str(manifest_path),
                    "--split", "dev",
                    "--mode", "easy",
                    "--neural-name", "KELLER",
                    "--out-dir", str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "summary_dev.md").is_file())
            self.assertTrue((out_dir / "summary_dev.csv").is_file())
            self.assertTrue((out_dir / "selection.json").is_file())
            self.assertTrue((out_dir / "per_query_comparison_dev_easy.csv").is_file())
            self.assertTrue((out_dir / "easy" / "ranking.csv").is_file())
            self.assertTrue((out_dir / "easy" / "metadata.json").is_file())
            self.assertTrue((out_dir / "significance_dev_easy.json").is_file())

            # Also verify Score Fusion end-to-end
            score_out_dir = tmp_dir / "score_out"
            rc_score = run_eval_main(
                [
                    "--bm25", str(bm25_path),
                    "--neural", str(keller_path),
                    "--labels", str(labels_json),
                    "--split-file", str(split_path),
                    "--manifest", str(manifest_path),
                    "--split", "dev",
                    "--mode", "easy",
                    "--fusion-method", "score",
                    "--alphas", "0.25", "0.50",
                    "--neural-name", "KELLER",
                    "--out-dir", str(score_out_dir),
                ]
            )
            self.assertEqual(rc_score, 0)
            self.assertTrue((score_out_dir / "easy" / "ranking.csv").is_file())

            # Verify 3-way RRF end-to-end with real BM25 + LEAD + KELLER dev16
            multi_out_dir = tmp_dir / "multi_out"
            rc_multi = run_multi_main(
                [
                    "--bm25", str(bm25_path),
                    "--lead", str(ROOT / "results/LEAD/dev16_easy_epoch3/ranking.csv"),
                    "--keller", str(keller_path),
                    "--labels", str(labels_json),
                    "--split-file", str(split_path),
                    "--manifest", str(manifest_path),
                    "--split", "dev",
                    "--mode", "easy",
                    "--weight-grid", "0.10,0.30,0.60",
                    "--out-dir", str(multi_out_dir),
                ]
            )
            self.assertEqual(rc_multi, 0)
            self.assertTrue((multi_out_dir / "easy" / "ranking.csv").is_file())
            self.assertTrue((multi_out_dir / "significance_dev_easy.json").is_file())

            # Verify official scripts/evaluate.py accepts RRF output with zero errors
            with (out_dir / "easy" / "ranking.csv").open("r", encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            per_q, summary = official_evaluate(
                rows, labels_payload, dev_ids, mode="easy", candidate_pool=easy_pools
            )
            self.assertEqual(len(per_q), 16)
            self.assertGreater(summary["mean_metrics"]["ndcg@10"], 0.0)

            rc_demo = build_demo_main(
                [
                    "--bm25", str(bm25_path),
                    "--neural", str(keller_path),
                    "--rrf", str(out_dir / "easy" / "ranking.csv"),
                    "--labels", str(labels_json),
                    "--neural-name", "KELLER",
                    "--out", str(demo_html),
                ]
            )
            self.assertEqual(rc_demo, 0)
            self.assertTrue(demo_html.is_file())
            html_text = demo_html.read_text(encoding="utf-8")
            self.assertIn("LeCaRD RRF Retrieval Demo", html_text)
            self.assertIn(dev_ids[0], html_text)


if __name__ == "__main__":
    unittest.main()
