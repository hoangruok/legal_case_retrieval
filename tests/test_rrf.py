import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from scripts.convert_ranking import convert
from scripts.evaluate import read_csv, read_json
from scripts.lecard import DEFAULT_SPLIT, json_hash
from scripts.rrf_demo import (
    MAIN_METHOD,
    METHODS,
    PAIR_METHOD,
    ROOT,
    candidate_label,
    candidate_options,
    load_candidate_texts,
    load_local_data,
    load_methods,
    load_translations,
    method_rows,
    outcome,
    query_groups,
    top_rows,
    top_table,
    translation_title,
    weight_text,
)
from scripts.rrf import (
    DEFAULT_MANIFEST,
    alpha_grid,
    file_sha256,
    fuse_scores,
    fusion_weights,
    load_run,
    parse_runs,
    permutation_test,
    simplex_grid,
)


SPLIT_HASH = "s" * 64


def write_run(directory: Path, rows, subset="dev", query_ids=("1",), split_hash=SPLIT_HASH):
    directory.mkdir(parents=True)
    with (directory / "ranking.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("query_id", "candidate_id", "rank", "score"))
        writer.writerows(rows)
    (directory / "metadata.json").write_text(json.dumps({
        "subset": subset, "evaluation_mode": "easy", "query_ids": list(query_ids),
        "split_sha256": split_hash, "method": "M", "checkpoint": None,
    }), encoding="utf-8")
    return directory


def loaded_from_ranks(ranks):
    return {name: {"ranks": value} for name, value in ranks.items()}


class GridTests(unittest.TestCase):
    def test_simplex_grid_excludes_single_run_points(self):
        grid = simplex_grid(["BM25", "LEAD", "KELLER"], 0.25)
        self.assertEqual(len(grid), 12)
        for weights in grid:
            self.assertEqual(sum(weights.values()), 1.0)
            self.assertLess(max(weights.values()), 1.0)
        self.assertEqual(len({tuple(w.values()) for w in grid}), 12)

    def test_invalid_grid_inputs(self):
        with self.assertRaisesRegex(ValueError, "Grid step"):
            simplex_grid(["A", "B"], 0.3)
        with self.assertRaisesRegex(ValueError, "exactly two runs"):
            alpha_grid(["A", "B", "C"], [0.5])
        with self.assertRaisesRegex(ValueError, r"\(0, 1\)"):
            alpha_grid(["A", "B"], [1.0])
        self.assertEqual(alpha_grid(["A", "B"], [0.75, 0.25]),
                         [{"A": 0.25, "B": 0.75}, {"A": 0.75, "B": 0.25}])

    def test_parse_runs_requires_names_and_two_runs(self):
        self.assertEqual(list(parse_runs(["A=x", "B=y"])), ["A", "B"])
        for values in (["A=x"], ["A=x", "A=y"], ["A", "B=y"]):
            with self.assertRaises(ValueError):
                parse_runs(values)


class FusionTests(unittest.TestCase):
    def test_weighted_rrf_matches_hand_calculation(self):
        pool = {"1": ["10", "11", "12"]}
        loaded = loaded_from_ranks({
            "A": {"1": {"10": 1, "11": 2, "12": 3}},
            "B": {"1": {"10": 3, "11": 1, "12": 2}},
        })
        fused = fuse_scores(loaded, {"A": 0.25, "B": 0.75}, ["1"], pool)
        self.assertEqual(fused["1"]["10"], math.fsum([0.25 / 61, 0.75 / 63]))
        self.assertEqual(fused["1"]["11"], math.fsum([0.25 / 62, 0.75 / 61]))
        order = [row["candidate_id"] for row in convert(fused, ["1"], pool)]
        self.assertEqual(order, ["11", "12", "10"])

    def test_symmetric_ranks_tie_and_break_by_numeric_id(self):
        pool = {"-3859": ["10", "9"]}
        loaded = loaded_from_ranks({
            "A": {"-3859": {"10": 1, "9": 2}},
            "B": {"-3859": {"10": 2, "9": 1}},
        })
        fused = fuse_scores(loaded, {"A": 1.0, "B": 1.0}, ["-3859"], pool)
        self.assertEqual(fused["-3859"]["10"], fused["-3859"]["9"])
        order = [row["candidate_id"] for row in convert(fused, ["-3859"], pool)]
        self.assertEqual(order, ["9", "10"])

    def test_zero_weight_run_does_not_change_order(self):
        pool = {"1": ["1", "2", "3"]}
        loaded = loaded_from_ranks({
            "A": {"1": {"1": 3, "2": 1, "3": 2}},
            "B": {"1": {"1": 1, "2": 2, "3": 3}},
        })
        fused = fuse_scores(loaded, {"A": 1.0, "B": 0.0}, ["1"], pool)
        order = [row["candidate_id"] for row in convert(fused, ["1"], pool)]
        self.assertEqual(order, ["2", "3", "1"])

    def test_invalid_weights_are_rejected(self):
        loaded = loaded_from_ranks({"A": {"1": {"1": 1}}, "B": {"1": {"1": 1}}})
        for weights in ({"A": 1.0}, {"A": -1.0, "B": 1.0}, {"A": 0.0, "B": 0.0}):
            with self.assertRaises(ValueError):
                fuse_scores(loaded, weights, ["1"], {"1": ["1"]})


class LoadRunTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.pool = {"1": ["10", "11"]}

    def tearDown(self):
        self.directory.cleanup()

    def test_valid_run_returns_ranks_and_hash(self):
        path = write_run(self.root / "ok", [(1, 11, 1, 0.9), (1, 10, 2, 0.5)])
        run = load_run(path, ["1"], self.pool, SPLIT_HASH, "dev", "easy")
        self.assertEqual(run["ranks"], {"1": {"11": 1, "10": 2}})
        self.assertEqual(run["ranking_sha256"], file_sha256(path / "ranking.csv"))

    def test_invalid_runs_are_rejected(self):
        cases = {
            "extra": ([(1, 11, 1, 0.9), (1, 10, 2, 0.5), (1, 12, 3, 0.1)], {}),
            "missing": ([(1, 11, 1, 0.9)], {}),
            "order": ([(1, 10, 1, 0.5), (1, 11, 2, 0.9)], {}),
            "split": ([(1, 11, 1, 0.9), (1, 10, 2, 0.5)], {"split_hash": "x" * 64}),
            "subset": ([(1, 11, 1, 0.9), (1, 10, 2, 0.5)], {"subset": "test"}),
        }
        for name, (rows, options) in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                load_run(write_run(self.root / name, rows, **options),
                         ["1"], self.pool, SPLIT_HASH, "dev", "easy")


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text("{}", encoding="utf-8")
        self.loaded = {"A": {"ranking_sha256": "a"}, "B": {"ranking_sha256": "b"}}
        self.selection = {
            "selection_subset": "dev", "selection_mode": "easy",
            "split_sha256": SPLIT_HASH, "manifest_sha256": file_sha256(self.manifest),
            "runs": {"A": {"ranking_sha256": "a"}, "B": {"ranking_sha256": "b"}},
            "weights": {"A": 0.25, "B": 0.75},
        }

    def tearDown(self):
        self.directory.cleanup()

    def args(self, subset="test", **changes):
        path = self.root / f"selection_{len(list(self.root.glob('selection_*')))}.json"
        path.write_text(json.dumps({**self.selection, **changes}), encoding="utf-8")
        return SimpleNamespace(equal=False, selection=path, mode="easy",
                               manifest=self.manifest, subset=subset)

    def test_frozen_dev_selection_is_reused(self):
        args = self.args()
        weights, source, digest = fusion_weights(args, self.loaded, SPLIT_HASH)
        self.assertEqual((weights, source), ({"A": 0.25, "B": 0.75}, "selection"))
        self.assertEqual(digest, file_sha256(args.selection))

    def test_mismatched_selection_is_rejected(self):
        cases = {
            "test selection": self.args(selection_subset="test"),
            "other split": self.args(split_sha256="x" * 64),
            "other runs": self.args(runs={"B": {}, "A": {}}),
            "changed dev ranking": self.args(subset="dev", runs={
                "A": {"ranking_sha256": "changed"}, "B": {"ranking_sha256": "b"}}),
        }
        for name, args in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                fusion_weights(args, self.loaded, SPLIT_HASH)

    def test_equal_weights(self):
        args = SimpleNamespace(equal=True)
        self.assertEqual(fusion_weights(args, self.loaded, SPLIT_HASH),
                         ({"A": 1.0, "B": 1.0}, "equal", None))


class PermutationTests(unittest.TestCase):
    def test_identical_and_shifted_scores(self):
        same = permutation_test([0.0] * 10, 1000, 42)
        self.assertEqual((same["mean_diff"], same["p_value"]), (0.0, 1.0))
        shifted = permutation_test([0.2] * 10, 1000, 42)
        self.assertAlmostEqual(shifted["mean_diff"], 0.2)
        self.assertLess(shifted["p_value"], 0.01)
        self.assertEqual(shifted, permutation_test([0.2] * 10, 1000, 42))


class SavedRunTests(unittest.TestCase):
    def test_single_run_weight_reproduces_saved_bm25_dev16(self):
        root = DEFAULT_SPLIT.parents[1]
        split = read_json(DEFAULT_SPLIT)
        query_ids = split["dev"]
        pool = read_json(DEFAULT_MANIFEST)["pools"]["easy"]
        runs = {
            "BM25": root / "results/bm25/train64/dev16/easy",
            "LEAD": root / "results/LEAD/dev16_easy_epoch3",
        }
        loaded = {name: load_run(path, query_ids, pool, json_hash(split), "dev", "easy")
                  for name, path in runs.items()}
        fused = fuse_scores(loaded, {"BM25": 1.0, "LEAD": 0.0}, query_ids, pool)
        actual = [(row["query_id"], row["candidate_id"], row["rank"])
                  for row in convert(fused, query_ids, pool)]
        saved = read_csv(runs["BM25"] / "ranking.csv", ("query_id", "candidate_id", "rank"))
        expected = [(row["query_id"], row["candidate_id"], int(row["rank"])) for row in saved]
        self.assertEqual(actual, expected)


class DemoTests(unittest.TestCase):
    def test_demo_reads_saved_test27_runs(self):
        methods = load_methods(ROOT, "test27")
        self.assertEqual(list(methods), [name for name, *_ in METHODS])
        for method in methods.values():
            self.assertEqual(len(method["query_ids"]), 27)
            self.assertEqual(sum(map(len, method["ranking"].values())), 812)
        qid = methods["KELLER"]["query_ids"][0]
        rows = top_rows(methods, MAIN_METHOD, qid, {qid: {}})
        self.assertEqual([row["Hạng"] for row in rows], list(range(1, 11)))
        self.assertEqual(set(rows[0]) - {"Hạng", "Candidate", "Nhãn"},
                         {"Hạng ở BM25", "Hạng ở LEAD", "Hạng ở KELLER"})
        table = top_table(methods, [MAIN_METHOD, PAIR_METHOD], qid, {qid: {rows[0]["Candidate"]: 3}})
        self.assertEqual(len(table), 10)
        self.assertEqual(table[0][MAIN_METHOD], f"{rows[0]['Candidate']} (nhãn 3)")
        self.assertIn(outcome(methods, qid, MAIN_METHOD, "KELLER"), ("better", "equal", "worse"))

    def test_demo_groups_match_significance_counts(self):
        methods = load_methods(ROOT, "test27")
        query_ids = methods["KELLER"]["query_ids"]
        for name, report in ((MAIN_METHOD, "lead_keller"), (PAIR_METHOD, "bm25_keller")):
            groups = list(query_groups(methods, query_ids, name, "KELLER").values())
            self.assertEqual(len(groups[1]), 5)
            result = read_json(
                ROOT / f"results/rrf/significance/test27_{report}_vs_keller.json"
            )["results"]["ndcg@10"]
            self.assertEqual([len(group) for group in groups[2:]],
                             [result["wins"], result["ties"], result["losses"]])

    def test_demo_weight_text(self):
        methods = load_methods(ROOT, "test27")
        self.assertEqual(weight_text(methods[MAIN_METHOD]["weights"]), "LEAD 0,5 · KELLER 0,5")
        self.assertEqual(weight_text(methods[PAIR_METHOD]["weights"]), "BM25 0,25 · KELLER 0,75")
        self.assertEqual(weight_text(methods["KELLER"]["weights"]), "—")
        rows = {row["Phương pháp"]: row for row in method_rows(methods)}
        self.assertEqual(list(rows), [name for name, *_ in METHODS])
        self.assertEqual(rows[MAIN_METHOD]["Trọng số"], "LEAD 0,5 · KELLER 0,5")

    def test_missing_local_data_is_optional(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(load_local_data(Path(directory)), ({}, {}))
            self.assertEqual(load_candidate_texts(Path(directory)), {})
            self.assertEqual(load_translations(Path(directory) / "vi/translations.json"), {})

    def test_translation_title_shows_excerpt_share(self):
        entry = {"vi": "x", "source_chars": 400, "total_chars": 37152}
        self.assertEqual(translation_title(entry), "Bản dịch đoạn đầu (400/37.152 ký tự gốc)")

    def test_candidate_options_cover_top10_by_best_rank(self):
        methods = load_methods(ROOT, "test27")
        names = ["BM25", "KELLER"]
        options = candidate_options(methods, names, "3862")
        expected = set(methods["BM25"]["ranking"]["3862"][:10]) | set(methods["KELLER"]["ranking"]["3862"][:10])
        self.assertEqual(set(options), expected)
        self.assertEqual(options[:2], ["6310", "21690"])
        self.assertEqual(candidate_label(methods, names, "3862", "6310", {"3862": {"6310": 3}}),
                         "6310 (nhãn 3)  |  BM25 #4 · KELLER #1")


if __name__ == "__main__":
    unittest.main()
