import csv
import json
import math
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from scripts.bm25 import BM25, Tokenizer
from scripts.convert_ranking import convert, read_scores
from scripts.evaluate import (
    DEFAULT_LABELS,
    DEFAULT_RUN,
    ROOT,
    compare_references,
    evaluate,
    load_manifest_pool,
    read_csv,
    read_json,
)
from scripts.lecard import json_hash, load_lecard


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.statistics = BM25.fit([
            ["a", "a", "b"], ["b", "c"], ["d"],
        ])

    def test_document_frequency_counts_documents_once(self):
        self.assertEqual(self.statistics["document_count"], 3)
        self.assertEqual(self.statistics["average_length"], 2)
        self.assertEqual(self.statistics["document_frequency"]["a"], 1)
        self.assertEqual(self.statistics["document_frequency"]["b"], 2)

    def test_score_matches_hand_calculated_formula(self):
        model = BM25(self.statistics, k1=1.2, b=0.75)
        expected = math.log(1 + 2.5 / 1.5) * (2 * 2.2) / (
            2 + 1.2 * (0.25 + 0.75 * 3 / 2)
        )
        self.assertAlmostEqual(
            model.score(Counter({"a": 1}), Counter({"a": 2, "b": 1})),
            expected,
        )

    def test_query_frequency_and_length_normalization(self):
        model = BM25(self.statistics)
        query = Counter({"a": 1})
        short = Counter({"a": 1})
        long = Counter({"a": 1, "b": 20})
        self.assertGreater(model.score(query, short), model.score(query, long))
        self.assertAlmostEqual(
            model.score(Counter({"a": 2}), short),
            2 * model.score(query, short),
        )

    def test_unseen_terms_do_not_update_statistics(self):
        model = BM25(self.statistics)
        self.assertEqual(
            model.score(Counter({"unknown": 1}), Counter({"unknown": 2})), 0
        )
        self.assertNotIn("unknown", model.document_frequency)

    def test_invalid_inputs(self):
        for documents in ([], [[]]):
            with self.subTest(documents=documents), self.assertRaises(ValueError):
                BM25.fit(documents)
        for k1, b in ((-1, 0.75), (float("nan"), 0.75), (1.2, 1.1)):
            with self.subTest(k1=k1, b=b), self.assertRaises(ValueError):
                BM25(self.statistics, k1, b)

    def test_character_tokenizer_normalizes_width_and_punctuation(self):
        tokenizer = Tokenizer("character")
        self.assertEqual(tokenizer("Ａ B, １２!"), ["a", "b", "1", "2"])


class ExportTests(unittest.TestCase):
    def test_saved_model_scores_round_trip_without_changing_ranks(self):
        rows = read_csv(
            DEFAULT_RUN / "ranking.csv", ("query_id", "candidate_id", "rank", "score")
        )
        scores = {}
        pools = {}
        for row in rows:
            qid, cid = row["query_id"], row["candidate_id"]
            scores.setdefault(qid, {})[cid] = float(row["score"])
            pools.setdefault(qid, []).append(cid)
        converted = convert(scores, list(pools), pools)
        expected = [
            (
                row["query_id"], row["candidate_id"],
                int(row["rank"]), float(row["score"]),
            )
            for row in rows
        ]
        actual = [
            (row["query_id"], row["candidate_id"], row["rank"], row["score"])
            for row in converted
        ]
        self.assertEqual(actual, expected)

    def test_export_preserves_scores_and_numeric_ties(self):
        rows = convert({"-3859": {"10": 0.5, "2": 0.5}}, ["-3859"],
                       {"-3859": ["10", "2"]})
        self.assertEqual([row["candidate_id"] for row in rows], ["2", "10"])
        self.assertEqual([row["score"] for row in rows], [0.5, 0.5])

    def test_missing_judged_scores_are_not_filled_with_zero(self):
        with self.assertRaisesRegex(ValueError, "Missing model scores"):
            convert({"5187": {"1": 0.5}}, ["5187"], {"5187": ["1", "50001"]})

    def test_rank_only_json_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ranking.json"
            path.write_text('{"1": [2, 3]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "actual candidate scores"):
                read_scores(path)


class SavedBM25Tests(unittest.TestCase):
    @unittest.skipUnless(DEFAULT_LABELS.is_file(), "Local LeCaRD labels required")
    def test_shared_evaluator_matches_both_dev_modes(self):
        split = json.loads((ROOT / "splits/lecard_split_seed42.json").read_text())
        manifest = json.loads((ROOT / "splits/lecard_candidate_pools.json").read_text())
        labels = read_json(DEFAULT_LABELS)
        for mode, count in (("easy", 483), ("hard", 1603)):
            with self.subTest(mode=mode):
                run = ROOT / "results/bm25/train64/dev16" / mode
                rows = read_csv(
                    run / "ranking.csv", ("query_id", "candidate_id", "rank", "score")
                )
                per_query, summary = evaluate(
                    rows, labels, split["dev"], mode=mode,
                    candidate_pool=manifest["pools"][mode],
                )
                self.assertEqual(summary["ranking_rows"], count)
                checks = compare_references(
                    run, per_query, summary, json_hash(split), mode=mode
                )
                self.assertEqual(checks["metrics_csv"]["values_checked"], 96)
                self.assertEqual(checks["metrics_csv"]["max_absolute_error"], 0)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.data = self.root / "data"
        for name in ("query", "label", "candidates"):
            (self.data / name).mkdir(parents=True)
        queries = [
            {"ridx": 1, "q": "alpha"},
            {"ridx": -2, "q": "beta"},
            {"ridx": 3, "q": "gamma"},
        ]
        (self.data / "query/query.json").write_text(
            "\n".join(json.dumps(row) for row in queries), encoding="utf-8"
        )
        labels = {str(row["ridx"]): {"10": 3, "2": 0} for row in queries}
        (self.data / "label/label_top30_dict.json").write_text(
            json.dumps(labels), encoding="utf-8"
        )
        with ZipFile(self.data / "candidates/candidates1.zip", "w") as archive:
            for row in queries:
                documents = {"10": "alpha beta", "2": "delta", "7": "alpha"}
                for cid, text in documents.items():
                    archive.writestr(
                        f'candidates1/{row["ridx"]}/{cid}.json',
                        json.dumps({"writId": cid, "ajjbqk": text}),
                    )
        self.split = self.root / "split.json"
        self.split.write_text(json.dumps({
            "train": ["1"], "dev": ["-2"], "test": ["3"],
        }), encoding="utf-8")

    def tearDown(self):
        self.temporary.cleanup()

    def run_bm25(self, *args):
        return subprocess.run([
            sys.executable, "-B", "-m", "scripts.bm25", *args,
            "--data-dir", str(self.data), "--split", str(self.split),
        ], capture_output=True, text=True)

    def test_loader_keeps_pools_and_deduplicates_corpus_by_source_identity(self):
        data = load_lecard(self.data)
        self.assertEqual(len(data.corpus(["1", "-2", "3"])), 3)
        self.assertEqual(data.pool(["-2"], "easy")["-2"], ["2", "10"])
        self.assertEqual(data.pool(["-2"], "hard")["-2"], ["2", "7", "10"])

    def test_missing_labeled_file_fails(self):
        path = self.data / "label/label_top30_dict.json"
        labels = json.loads(path.read_text(encoding="utf-8"))
        labels["1"]["999"] = 3
        path.write_text(json.dumps(labels), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Missing labeled candidate files"):
            load_lecard(self.data)

    def test_manifest_rejects_changed_label_values(self):
        data = load_lecard(self.data)
        split = json.loads(self.split.read_text(encoding="utf-8"))
        manifest_path = self.root / "manifest.json"
        manifest_path.write_text(json.dumps(data.manifest(split)), encoding="utf-8")
        labels = {qid: dict(values) for qid, values in data.labels.items()}
        labels["-2"]["10"] = 2
        with self.assertRaisesRegex(ValueError, "label values differ"):
            load_manifest_pool(manifest_path, json_hash(split), labels, ["-2"], "easy")

    def test_fit_tune_and_rank_cli(self):
        index = self.root / "index"
        tuned = self.root / "tuned"
        for args in (
            ("fit", "--tokenizer", "character", "--output-dir", str(index)),
            ("tune", "--index-dir", str(index), "--k1-grid", "1.2",
             "--b-grid", "0.75", "--output-dir", str(tuned)),
            ("rank", "--index-dir", str(index), "--selection",
             str(tuned / "selection.json"), "--output-dir", str(self.root / "rank")),
        ):
            result = self.run_bm25(*args)
            self.assertEqual(result.returncode, 0, result.stderr)
        with (self.root / "rank/ranking.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2)
        self.assertEqual({row["query_id"] for row in rows}, {"-2"})
        self.assertTrue((self.root / "rank/metrics.csv").is_file())
        self.assertTrue((self.root / "rank/metadata.json").is_file())
        result = self.run_bm25(
            "rank", "--index-dir", str(index), "--subset", "test",
            "--output-dir", str(self.root / "test_without_selection"),
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("frozen dev selection", result.stderr)


if __name__ == "__main__":
    unittest.main()
