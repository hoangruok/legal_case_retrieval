import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rrf.schema import (
    ValidationError,
    load_candidate_pools,
    load_labels,
    load_rankings,
    load_split_ids,
    save_rankings_csv,
    save_rankings_json,
    validate_rankings,
)


class SchemaTests(unittest.TestCase):
    def test_load_split_ids_and_manifest_from_repo(self):
        split_path = ROOT / "splits" / "lecard_split_seed42.json"
        manifest_path = ROOT / "splits" / "lecard_candidate_pools.json"
        dev_ids = load_split_ids(split_path, "dev")
        test_ids = load_split_ids(split_path, "test")
        all_ids = load_split_ids(split_path, "all")

        self.assertEqual(len(dev_ids), 16)
        self.assertEqual(len(test_ids), 27)
        self.assertEqual(len(all_ids), 107)
        self.assertIn("-1071", all_ids)

        easy_pools = load_candidate_pools(manifest_path, "easy")
        self.assertEqual(sum(len(easy_pools[q]) for q in dev_ids), 483)
        self.assertEqual(sum(len(easy_pools[q]) for q in test_ids), 812)

    def test_load_keller_3col_csv_and_numeric_tie_break(self):
        with tempfile.TemporaryDirectory() as tmp:
            keller_csv = Path(tmp) / "keller_scores.csv"
            with keller_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["query_id", "candidate_id", "score"])
                # Tie between candidate 10 and 2 -> numeric ascending requires 2 before 10
                w.writerow(["5156", "10", "0.80"])
                w.writerow(["5156", "2", "0.80"])
                w.writerow(["5156", "100", "0.95"])

            rankings = load_rankings(keller_csv)
            self.assertEqual([x.candidate_id for x in rankings["5156"]], ["100", "2", "10"])
            self.assertEqual([x.rank for x in rankings["5156"]], [1, 2, 3])

    def test_load_real_bm25_and_keller_dev16_match_manifest(self):
        split_path = ROOT / "splits" / "lecard_split_seed42.json"
        manifest_path = ROOT / "splits" / "lecard_candidate_pools.json"
        dev_ids = load_split_ids(split_path, "dev")
        easy_pools = load_candidate_pools(manifest_path, "easy")

        bm25 = load_rankings(ROOT / "results/bm25/train64/dev16/easy/ranking.csv")
        keller = load_rankings(ROOT / "results/KELLER/dev16_scores_step80.csv")

        validate_rankings(bm25, expected_query_ids=dev_ids, candidate_pool=easy_pools)
        validate_rankings(keller, expected_query_ids=dev_ids, candidate_pool=easy_pools)

    def test_load_json_and_csv_adapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            json_path = tmp_dir / "lead.json"
            json_path.write_text(
                json.dumps({"5156": [101, 102, 103], "3805": {"10": 0.5, "2": 0.5}}),
                encoding="utf-8",
            )
            r_json = load_rankings(json_path)
            self.assertEqual([x.candidate_id for x in r_json["5156"]], ["101", "102", "103"])
            self.assertEqual([x.candidate_id for x in r_json["3805"]], ["2", "10"])

            csv_path = tmp_dir / "bm25.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["query_id", "candidate_id", "rank", "score"])
                w.writerow(["5156", "102", "2", "0.7"])
                w.writerow(["5156", "101", "1", "0.9"])
                w.writerow(["5156", "103", "3", "0.5"])

            r_csv = load_rankings(csv_path)
            self.assertEqual([x.candidate_id for x in r_csv["5156"]], ["101", "102", "103"])
            self.assertAlmostEqual(r_csv["5156"][0].score, 0.9)

            out_csv = tmp_dir / "out.csv"
            out_json = tmp_dir / "out.json"
            save_rankings_csv(r_csv, out_csv)
            save_rankings_json(r_csv, out_json)
            self.assertEqual(len(load_rankings(out_csv)["5156"]), 3)
            self.assertEqual(len(load_rankings(out_json)["5156"]), 3)

    def test_validate_rejects_duplicate_candidate_and_missing_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "bad.json"
            json_path.write_text(json.dumps({"5156": ["1", "1"]}), encoding="utf-8")
            bad = load_rankings(json_path)
            with self.assertRaises(ValidationError):
                validate_rankings(bad)

            json_path.write_text(json.dumps({"5156": ["1", "2"]}), encoding="utf-8")
            good = load_rankings(json_path)
            with self.assertRaises(ValidationError):
                validate_rankings(good, expected_query_ids=["5156", "3805"])

            # Rank 1 has lower score than Rank 2 -> verify_score_order must reject
            bad_score_csv = Path(tmp) / "bad_order.csv"
            with bad_score_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["query_id", "candidate_id", "rank", "score"])
                w.writerow(["5156", "1", "1", "0.2"])
                w.writerow(["5156", "2", "2", "0.9"])
            bad_order = load_rankings(bad_score_csv)
            with self.assertRaises(ValidationError):
                validate_rankings(bad_order, verify_score_order=True)

    def test_load_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "labels.json"
            p.write_text(json.dumps({"5156": {"101": 3, "102": 1}}), encoding="utf-8")
            labels = load_labels(p)
            self.assertEqual(labels["5156"]["101"], 3)


if __name__ == "__main__":
    unittest.main()
