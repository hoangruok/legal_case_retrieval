import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import math
import platform
import time
import unicodedata
from collections import Counter
from pathlib import Path

from scripts.evaluate import evaluate, read_json, validate_split
from scripts.lecard import DEFAULT_DATA, DEFAULT_SPLIT, json_hash, load_lecard


class BM25:
    def __init__(self, statistics, k1: float = 1.2, b: float = 0.75):
        if not math.isfinite(k1) or k1 < 0:
            raise ValueError("k1 must be finite and nonnegative")
        if not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be in [0, 1]")
        self.count = statistics["document_count"]
        self.average_length = statistics["average_length"]
        self.document_frequency = statistics["document_frequency"]
        if (
            type(self.count) is not int or self.count < 1
            or not math.isfinite(self.average_length) or self.average_length <= 0
        ):
            raise ValueError("BM25 requires a nonempty corpus")
        if any(type(value) is not int or not 1 <= value <= self.count
               for value in self.document_frequency.values()):
            raise ValueError("Document frequencies must be between 1 and corpus size")
        self.k1 = k1
        self.b = b

    @staticmethod
    def fit(documents):
        count = 0
        total_length = 0
        document_frequency = Counter()
        for document in documents:
            terms = Counter(document)
            length = sum(terms.values())
            if length == 0:
                raise ValueError("Empty tokenized document in corpus")
            count += 1
            total_length += length
            document_frequency.update(terms.keys())
        if count == 0:
            raise ValueError("Cannot fit an empty corpus")
        return {
            "document_count": count,
            "average_length": total_length / count,
            "document_frequency": dict(sorted(document_frequency.items())),
        }

    def score(self, query: Counter, document: Counter) -> float:
        length = sum(document.values())
        normalization = self.k1 * (
            1 - self.b + self.b * length / self.average_length
        )
        score = 0.0
        for term, query_frequency in query.items():
            frequency = document.get(term, 0)
            document_frequency = self.document_frequency.get(term, 0)
            if frequency == 0 or document_frequency == 0:
                continue
            idf = math.log1p(
                (self.count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            score += (
                query_frequency * idf * frequency * (self.k1 + 1)
                / (frequency + normalization)
            )
        return score


class Tokenizer:
    def __init__(self, name: str):
        self.name = name
        self.spec = {
            "name": name,
            "normalization": "NFKC_lower",
            "filter": "at_least_one_alphanumeric_character",
        }
        if name == "jieba":
            try:
                import jieba
            except ImportError as error:
                raise ValueError("Install jieba from requirements-bm25.txt") from error
            jieba.setLogLevel(logging.ERROR)
            self.segmenter = jieba.Tokenizer()
            self.segmenter.initialize()
            with self.segmenter.get_dict_file() as stream:
                dictionary_hash = hashlib.sha256(stream.read()).hexdigest()
            self.spec.update({
                "version": importlib.metadata.version("jieba"),
                "dictionary_sha256": dictionary_hash,
                "hmm": False,
            })
        elif name != "character":
            raise ValueError(f"Unsupported tokenizer: {name}")

    def __call__(self, text: str) -> list[str]:
        normalized = unicodedata.normalize("NFKC", text).lower()
        tokens = (
            self.segmenter.cut(normalized, HMM=False)
            if self.name == "jieba" else iter(normalized)
        )
        return [token for token in tokens if any(char.isalnum() for char in token)]


def write_json(path: Path, value) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def prepare_tokens(dataset, query_ids, tokenizer, mode):
    queries = {qid: Counter(tokenizer(dataset.queries[qid])) for qid in query_ids}
    documents = {}
    pools = dataset.pool(query_ids, mode)
    for qid, ids in pools.items():
        for cid in ids:
            candidate = dataset.candidates[qid][cid]
            if candidate.identity not in documents:
                documents[candidate.identity] = Counter(tokenizer(candidate.text))
    return queries, documents, pools


def rank_queries(dataset, query_ids, model, prepared):
    queries, documents, pools = prepared
    rows = []
    for qid in query_ids:
        scores = [
            (cid, model.score(
                queries[qid], documents[dataset.candidates[qid][cid].identity]
            ))
            for cid in pools[qid]
        ]
        scores.sort(key=lambda pair: (-pair[1], int(pair[0])))
        rows.extend({
            "query_id": qid, "candidate_id": cid, "rank": rank, "score": score
        } for rank, (cid, score) in enumerate(scores, start=1))
    return rows


def write_ranking(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("query_id", "candidate_id", "rank", "score")
        )
        writer.writeheader()
        writer.writerows(rows)


def fit(args, dataset, split, tokenizer) -> None:
    query_ids = (
        sorted(dataset.queries, key=int) if args.corpus == "known"
        else split["train"]
    )
    corpus = dataset.corpus(query_ids)
    statistics = BM25.fit(tokenizer(text) for text in corpus.values())
    statistics.update({
        "schema_version": 1,
        "variant": "okapi_log1p_idf",
        "query_term_weight": "raw_frequency",
        "unseen_term_idf": 0,
        "tokenizer": tokenizer.spec,
        "corpus_scope": args.corpus,
        "corpus_query_ids": query_ids,
        "corpus_sha256": json_hash({
            identity: hashlib.sha256(text.encode("utf-8")).hexdigest()
            for identity, text in corpus.items()
        }),
        "candidate_content_sha256": dataset.source_sha256["candidate_content"],
        "split_sha256": json_hash(split),
    })
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_json(args.output_dir / "statistics.json", statistics)
    print(json.dumps({
        "document_count": statistics["document_count"],
        "average_length": statistics["average_length"],
        "vocabulary_size": len(statistics["document_frequency"]),
        "corpus_scope": args.corpus,
    }, indent=2))


def load_index(args, dataset, split):
    statistics = read_json(args.index_dir / "statistics.json")
    if statistics["variant"] != "okapi_log1p_idf":
        raise ValueError("Unsupported BM25 variant")
    if statistics["split_sha256"] != json_hash(split):
        raise ValueError("BM25 index uses a different split")
    if statistics["candidate_content_sha256"] != dataset.source_sha256[
        "candidate_content"
    ]:
        raise ValueError("Candidate data changed after fitting BM25")
    tokenizer = Tokenizer(statistics["tokenizer"]["name"])
    if tokenizer.spec != statistics["tokenizer"]:
        raise ValueError("Tokenizer differs from the fitted index")
    return statistics, tokenizer


def run_metadata(args, dataset, split, statistics, query_ids, k1, b):
    return {
        "method": "bm25_from_scratch",
        "variant": statistics["variant"],
        "subset": args.subset,
        "evaluation_mode": args.mode,
        "query_ids": query_ids,
        "query_count": len(query_ids),
        "split_sha256": json_hash(split),
        "source_sha256": dataset.source_sha256,
        "statistics_sha256": hashlib.sha256(
            (args.index_dir / "statistics.json").read_bytes()
        ).hexdigest(),
        "corpus_scope": statistics["corpus_scope"],
        "corpus_document_count": statistics["document_count"],
        "query_field": "q",
        "candidate_field": "ajjbqk",
        "tokenizer": statistics["tokenizer"],
        "k1": k1,
        "b": b,
        "python": platform.python_version(),
        "score_type": "bm25",
        "tie_break": "candidate_id_numeric_ascending",
        "timing_note": (
            "ranking_seconds includes tokenization and scoring; excludes raw data "
            "loading, tokenizer initialization and statistics loading"
        ),
    }


def tune(args, dataset, split) -> None:
    statistics, tokenizer = load_index(args, dataset, split)
    query_ids = split["dev"]
    prepared = prepare_tokens(dataset, query_ids, tokenizer, "easy")
    trials = []
    for k1 in sorted(set(args.k1_grid)):
        for b in sorted(set(args.b_grid)):
            model = BM25(statistics, k1=k1, b=b)
            rows = rank_queries(dataset, query_ids, model, prepared)
            _, summary = evaluate(rows, dataset.labels, query_ids)
            trials.append({"k1": k1, "b": b, **summary["mean_metrics"]})
    best = min(trials, key=lambda row: (
        -row["ndcg@10"], -row["map"], row["k1"], row["b"]
    ))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "grid.csv").open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(trials[0]))
        writer.writeheader()
        writer.writerows(trials)
    selection = {
        "selection_subset": "dev",
        "selection_mode": "easy",
        "selection_metric": "ndcg@10",
        "selection_tie_break": ["map_descending", "k1_ascending", "b_ascending"],
        "split_sha256": json_hash(split),
        "source_sha256": dataset.source_sha256,
        "statistics_sha256": hashlib.sha256(
            (args.index_dir / "statistics.json").read_bytes()
        ).hexdigest(),
        "k1": best["k1"],
        "b": best["b"],
        "dev_mean_metrics": {key: value for key, value in best.items()
                             if key not in ("k1", "b")},
    }
    write_json(args.output_dir / "selection.json", selection)
    print(json.dumps(selection, indent=2))


def rank(args, dataset, split) -> None:
    statistics, tokenizer = load_index(args, dataset, split)
    selection = read_json(args.selection) if args.selection else None
    k1, b = args.k1, args.b
    if selection:
        if selection["split_sha256"] != json_hash(split):
            raise ValueError("Selection uses a different split")
        if selection["source_sha256"] != dataset.source_sha256:
            raise ValueError("Data changed after selecting BM25 parameters")
        digest = hashlib.sha256(
            (args.index_dir / "statistics.json").read_bytes()
        ).hexdigest()
        if selection["statistics_sha256"] != digest:
            raise ValueError("Selection uses a different BM25 index")
        k1, b = selection["k1"], selection["b"]
    elif args.subset == "test":
        raise ValueError("Test ranking requires a frozen dev selection file")
    query_ids = split[args.subset]
    started = time.perf_counter()
    prepared = prepare_tokens(dataset, query_ids, tokenizer, args.mode)
    rows = rank_queries(dataset, query_ids, BM25(statistics, k1, b), prepared)
    metadata = run_metadata(args, dataset, split, statistics, query_ids, k1, b)
    metadata["ranking_seconds"] = time.perf_counter() - started
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_ranking(args.output_dir / "ranking.csv", rows)
    if args.subset != "test":
        per_query, summary = evaluate(
            rows, dataset.labels, query_ids, mode=args.mode,
            candidate_pool=prepared[2],
        )
        with (args.output_dir / "metrics.csv").open(
            "x", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(per_query[0]))
            writer.writeheader()
            writer.writerows(per_query)
        metadata["mean_metrics"] = summary["mean_metrics"]
    write_json(args.output_dir / "metadata.json", metadata)
    print(json.dumps({
        "subset": args.subset, "mode": args.mode, "queries": len(query_ids),
        "ranking_rows": len(rows), "k1": k1, "b": b,
        "mean_metrics": metadata.get("mean_metrics"),
    }, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fit and run BM25 from scratch.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "tune", "rank"):
        command = commands.add_parser(name)
        command.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
        command.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
        command.add_argument("--output-dir", type=Path, required=True)
        if name != "fit":
            command.add_argument("--index-dir", type=Path, required=True)
    commands.choices["fit"].add_argument(
        "--tokenizer", choices=("jieba", "character"), default="jieba"
    )
    commands.choices["fit"].add_argument(
        "--corpus", choices=("known", "train"), default="known"
    )
    commands.choices["tune"].add_argument(
        "--k1-grid", type=float, nargs="+", default=[0.8, 1.2, 1.5]
    )
    commands.choices["tune"].add_argument(
        "--b-grid", type=float, nargs="+", default=[0.25, 0.5, 0.75]
    )
    rank_parser = commands.choices["rank"]
    rank_parser.add_argument("--subset", choices=("dev", "test"), default="dev")
    rank_parser.add_argument("--mode", choices=("easy", "hard"), default="easy")
    rank_parser.add_argument("--selection", type=Path)
    rank_parser.add_argument("--k1", type=float, default=1.2)
    rank_parser.add_argument("--b", type=float, default=0.75)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        split = read_json(args.split)
        validate_split(split, "dev")
        dataset = load_lecard(args.data_dir)
        if set(dataset.queries) != {qid for ids in split.values() for qid in ids}:
            raise ValueError("Split and raw query IDs differ")
        if args.command == "fit":
            fit(args, dataset, split, Tokenizer(args.tokenizer))
        elif args.command == "tune":
            tune(args, dataset, split)
        else:
            rank(args, dataset, split)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"BM25 failed: {error}\n")


if __name__ == "__main__":
    main()
