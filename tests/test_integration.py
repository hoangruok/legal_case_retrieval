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
from scripts.run_rrf_eval import main as run_eval_main
from src.rrf.schema import load_split_ids


class IntegrationTests(unittest.TestCase):
    def test_end_to_end_eval_and_demo_on_dev16_split(self):
        split_path = ROOT / "splits" / "lecard_split_seed42.json"
        dev_ids = load_split_ids(split_path, "dev")
        self.assertEqual(len(dev_ids), 16)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bm25_json = tmp_dir / "bm25_dev.json"
            neural_csv = tmp_dir / "neural_dev.csv"
            labels_json = tmp_dir / "labels.json"
            out_dir = tmp_dir / "rrf_out"
            demo_html = tmp_dir / "demo" / "index.html"

            bm25_payload = {}
            labels_payload = {}

            with neural_csv.open("w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["query_id", "candidate_id", "rank", "score"])
                for qid in dev_ids:
                    # 30 labeled candidates + 70 unlabeled for BM25 (100 total)
                    # Neural outputs only the 30 labeled candidates (CaseEncoder style)
                    labeled_cids = [f"{qid}_c{i}" for i in range(1, 31)]
                    unlabeled_cids = [f"{qid}_u{i}" for i in range(1, 71)]
                    bm25_payload[qid] = unlabeled_cids[:2] + labeled_cids + unlabeled_cids[2:]

                    labels_payload[qid] = {
                        cid: (3 if i < 5 else (2 if i < 15 else 1))
                        for i, cid in enumerate(labeled_cids)
                    }
                    # Neural ranks labeled candidates in slightly different order
                    neural_order = list(reversed(labeled_cids[:6])) + labeled_cids[6:]
                    for rank_idx, cid in enumerate(neural_order, start=1):
                        writer.writerow([qid, cid, rank_idx, f"{1.0 / rank_idx:.6f}"])

            bm25_json.write_text(json.dumps(bm25_payload), encoding="utf-8")
            labels_json.write_text(json.dumps(labels_payload), encoding="utf-8")

            rc = run_eval_main(
                [
                    "--bm25", str(bm25_json),
                    "--neural", str(neural_csv),
                    "--labels", str(labels_json),
                    "--split-file", str(split_path),
                    "--split", "dev",
                    "--neural-name", "CaseEncoder",
                    "--out-dir", str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue((out_dir / "summary_dev.md").is_file())
            self.assertTrue((out_dir / "summary_dev.csv").is_file())
            self.assertTrue((out_dir / "rrf_dev_alpha050.csv").is_file())
            self.assertTrue((out_dir / "rrf_dev_alpha050.json").is_file())

            summary_md = (out_dir / "summary_dev.md").read_text(encoding="utf-8")
            self.assertIn("BM25", summary_md)
            self.assertIn("CaseEncoder", summary_md)
            self.assertIn("RRF(k=60,alpha=0.50)", summary_md)

            rc_demo = build_demo_main(
                [
                    "--bm25", str(bm25_json),
                    "--neural", str(neural_csv),
                    "--rrf", str(out_dir / "rrf_dev_alpha050.json"),
                    "--labels", str(labels_json),
                    "--neural-name", "CaseEncoder",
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
