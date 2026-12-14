import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "results/bm25/train64/dev16/easy"
DEFAULT_LABELS = ROOT / "data/LeCaRD/label/label_top30_dict.json"
CUTOFFS = (10, 20, 30)
NDCG_KEYS = tuple(f"ndcg@{k}" for k in CUTOFFS)
TOLERANCE = 1e-9


def read_json(path: Path):
    def unique_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=unique_keys)


def read_csv(path: Path, required: Sequence[str]) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(required).issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: required columns: {', '.join(required)}")
        return list(reader)


def validate_split(split: dict[str, list[str]], subset: str) -> list[str]:
    seen = set()
    for name in ("train", "dev", "test"):
        ids = split[name]
        if not isinstance(ids, list) or not ids:
            raise ValueError(f"Empty or invalid {name} split")
        for qid in ids:
            if not isinstance(qid, str) or str(int(qid)) != qid:
                raise ValueError(f"Query ID must be a canonical integer string: {qid}")
            if qid in seen:
                raise ValueError(f"Duplicate or overlapping query ID: {qid}")
            seen.add(qid)
    return split[subset]


def ndcg_at_k(gains: Sequence[int], k: int) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    ideal = sorted(gains, reverse=True)
    dcg = sum(
        gain / math.log2(rank + 1)
        for rank, gain in enumerate(gains[:k], start=1)
    )
    idcg = sum(
        gain / math.log2(rank + 1)
        for rank, gain in enumerate(ideal[:k], start=1)
    )
    return dcg / idcg if idcg else 0.0


def query_metrics(gains: Sequence[int]) -> dict[str, float | int]:
    relevant = [gain == 3 for gain in gains]
    hits = 0
    precision_sum = 0.0
    for rank, is_relevant in enumerate(relevant, start=1):
        if is_relevant:
            hits += 1
            precision_sum += hits / rank
    return {
        **{f"ndcg@{k}": ndcg_at_k(gains, k) for k in CUTOFFS},
        "p@5": sum(relevant[:5]) / 5,
        "p@10": sum(relevant[:10]) / 10,
        "ap": precision_sum / hits if hits else 0.0,
        "relevant_count": hits,
    }


def evaluate(
    rows: list[dict[str, str]],
    labels: dict[str, dict[str, int]],
    query_ids: Sequence[str],
    *,
    mode: str = "easy",
    candidate_pool: dict[str, list[str]] | None = None,
):
    if mode not in ("easy", "hard"):
        raise ValueError(f"Unknown evaluation mode: {mode}")
    if mode == "hard" and candidate_pool is None:
        raise ValueError("Hard evaluation requires an explicit candidate pool")
    if not query_ids or len(set(query_ids)) != len(query_ids):
        raise ValueError("Expected query IDs must be nonempty and unique")
    by_query = defaultdict(list)
    for row in rows:
        qid, cid = row["query_id"], row["candidate_id"]
        if not isinstance(cid, str) or str(int(cid)) != cid:
            raise ValueError(f"Invalid candidate ID: {cid}")
        score = float(row["score"])
        if not math.isfinite(score):
            raise ValueError(f"Non-finite score: {qid}/{cid}")
        by_query[qid].append({
            "candidate_id": cid,
            "rank": int(row["rank"]),
            "score": score,
        })
    if set(by_query) != set(query_ids):
        raise ValueError("Ranking query IDs do not match the selected split")

    per_query = []
    for qid in query_ids:
        query_labels = labels[qid]
        if any(
            type(gain) is not int or gain not in (0, 1, 2, 3)
            for gain in query_labels.values()
        ):
            raise ValueError(f"Labels must be integers in [0, 3]: {qid}")
        ranked = sorted(by_query[qid], key=lambda row: row["rank"])
        ids = [row["candidate_id"] for row in ranked]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate candidate ID: {qid}")
        expected_pool = set(query_labels)
        if candidate_pool is not None:
            declared = candidate_pool[qid]
            if len(set(declared)) != len(declared):
                raise ValueError(f"Duplicate ID in candidate pool: {qid}")
            if mode == "easy" and set(declared) != expected_pool:
                raise ValueError(f"Easy pool differs from labels: {qid}")
            if not expected_pool.issubset(declared):
                raise ValueError(f"Candidate pool omits labeled candidates: {qid}")
            expected_pool = set(declared)
        if set(ids) != expected_pool:
            raise ValueError(f"Candidate pool differs from labels: {qid}")
        if [row["rank"] for row in ranked] != list(range(1, len(ranked) + 1)):
            raise ValueError(f"Ranks must be consecutive starting at 1: {qid}")
        expected = sorted(
            ranked,
            key=lambda row: (-row["score"], int(row["candidate_id"])),
        )
        if ids != [row["candidate_id"] for row in expected]:
            raise ValueError(f"Rank disagrees with score/numeric tie rule: {qid}")
        gains = [query_labels.get(cid, 0) for cid in ids]
        per_query.append({
            "query_id": qid,
            "candidate_count": len(ids),
            "judged_count": len(query_labels),
            "unjudged_count": len(ids) - len(query_labels),
            **query_metrics(gains),
        })

    mean_metrics = {
        key: sum(row[key] for row in per_query) / len(per_query)
        for key in (*NDCG_KEYS, "p@5", "p@10")
    }
    mean_metrics["map"] = sum(row["ap"] for row in per_query) / len(per_query)
    summary = {
        "query_count": len(per_query),
        "ranking_rows": len(rows),
        "queries_without_label3": [
            row["query_id"] for row in per_query if row["relevant_count"] == 0
        ],
        "mean_metrics": mean_metrics,
    }
    return per_query, summary


def compare_references(
    run_dir: Path, per_query, summary, split_hash: str, *, mode: str = "easy"
):
    checks = {}
    reference_path = run_dir / "metrics.csv"
    if reference_path.is_file():
        saved = read_csv(reference_path, ("query_id", "candidate_count", *NDCG_KEYS))
        by_query = {row["query_id"]: row for row in saved}
        expected_ids = {row["query_id"] for row in per_query}
        if len(by_query) != len(saved) or set(by_query) != expected_ids:
            raise ValueError("Reference metrics query IDs are duplicated or different")
        errors = []
        for row in per_query:
            ref = by_query[row["query_id"]]
            if int(ref["candidate_count"]) != row["candidate_count"]:
                raise ValueError(
                    f"Reference candidate count mismatch: {row['query_id']}"
                )
            for key in (*NDCG_KEYS, "p@5", "p@10", "ap"):
                if key not in ref:
                    continue
                error = abs(row[key] - float(ref[key]))
                if not math.isfinite(error) or error > TOLERANCE:
                    raise ValueError(
                        f"Reference metric mismatch: {row['query_id']} {key}"
                    )
                errors.append(error)
        checks["metrics_csv"] = {
            "values_checked": len(errors),
            "max_absolute_error": max(errors),
            "matched": True,
        }

    metadata_path = run_dir / "metadata.json"
    if metadata_path.is_file():
        metadata = read_json(metadata_path)
        if metadata.get("evaluation_mode", "easy") != mode:
            raise ValueError("Reference metadata uses a different evaluation mode")
        expected_ids = [row["query_id"] for row in per_query]
        if metadata["query_ids"] != expected_ids:
            raise ValueError("Metadata query order differs from the selected split")
        if metadata["split_sha256"] != split_hash:
            raise ValueError("Metadata split hash mismatch")
        if metadata.get("query_count", len(expected_ids)) != len(expected_ids):
            raise ValueError("Metadata query count mismatch")
        saved_metrics = metadata.get("mean_metrics", {})
        checked_metrics = []
        for key in summary["mean_metrics"]:
            if key not in saved_metrics:
                continue
            saved_mean = float(saved_metrics[key])
            if not math.isclose(
                saved_mean,
                summary["mean_metrics"][key],
                rel_tol=0,
                abs_tol=TOLERANCE,
            ):
                raise ValueError(f"Metadata mean mismatch: {key}")
            checked_metrics.append(key)
        checks["metadata_json"] = {
            "matched": True,
            "mean_metrics_checked": checked_metrics,
        }
    return checks


def load_manifest_pool(path: Path, split_hash: str, labels, query_ids, mode: str):
    manifest = read_json(path)
    if manifest["split_sha256"] != split_hash:
        raise ValueError("Candidate manifest split hash mismatch")
    pool = manifest["pools"][mode]
    for qid in query_ids:
        canonical = json.dumps(labels[qid], sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if digest != manifest["label_query_sha256"][qid]:
            raise ValueError(f"Manifest and evaluation label values differ: {qid}")
    if mode == "easy":
        for qid in query_ids:
            if set(manifest["pools"]["easy"][qid]) != set(labels[qid]):
                raise ValueError(f"Manifest and evaluation labels differ: {qid}")
    return pool


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate and evaluate retrieval rankings."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN,
        help="Directory containing ranking.csv and optional metrics.csv/metadata.json",
    )
    parser.add_argument(
        "--labels", type=Path, default=DEFAULT_LABELS
    )
    parser.add_argument(
        "--split", type=Path, default=ROOT / "splits/lecard_split_seed42.json"
    )
    parser.add_argument("--subset", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--mode", choices=("easy", "hard"), default="easy")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--skip-reference-checks", action="store_true")
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="New directory for per_query.csv and summary.json",
    )
    return parser


def write_results(output_dir: Path, per_query, summary) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "per_query.csv").open(
        "x", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_query[0]))
        writer.writeheader()
        writer.writerows(per_query)
    with (output_dir / "summary.json").open("x", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        split = read_json(args.split)
        query_ids = validate_split(split, args.subset)
        canonical_split = json.dumps(split, sort_keys=True, separators=(",", ":"))
        split_hash = hashlib.sha256(canonical_split.encode("utf-8")).hexdigest()
        ranking_path = args.run_dir / "ranking.csv"
        rows = read_csv(ranking_path, ("query_id", "candidate_id", "rank", "score"))
        labels = read_json(args.labels)
        candidate_pool = None
        if args.manifest:
            candidate_pool = load_manifest_pool(
                args.manifest, split_hash, labels, query_ids, args.mode
            )
        per_query, summary = evaluate(
            rows,
            labels,
            query_ids,
            mode=args.mode,
            candidate_pool=candidate_pool,
        )
        summary["split_sha256"] = split_hash
        summary["subset"] = args.subset
        summary["evaluation_mode"] = args.mode
        summary["reference_checks"] = {}
        if not args.skip_reference_checks:
            summary["reference_checks"] = compare_references(
                args.run_dir, per_query, summary, split_hash, mode=args.mode
            )
        summary["input_sha256"] = {
            "ranking": hashlib.sha256(ranking_path.read_bytes()).hexdigest(),
            "labels": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
        }
        if args.manifest:
            summary["input_sha256"]["manifest"] = hashlib.sha256(
                args.manifest.read_bytes()
            ).hexdigest()
        summary["protocol"] = {
            "candidate_pool": (
                "all_ids_in_supplied_labels_per_query" if args.mode == "easy"
                else "explicit_manifest_including_all_labeled_candidates"
            ),
            "unjudged_gain": None if args.mode == "easy" else 0,
            "gain": "linear_label",
            "discount": "log2(rank + 1)",
            "idcg": "same_candidate_pool",
            "zero_idcg": 0,
            "relevance_label": 3,
            "ap": "full_ranking; zero_when_no_relevant",
            "p@5_denominator": 5,
            "p@10_denominator": 10,
            "aggregation": "macro_mean_per_query",
            "tie_break": "candidate_id_numeric_ascending",
        }
        if args.output_dir:
            write_results(args.output_dir, per_query, summary)
        print(json.dumps(summary, ensure_ascii=True, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
