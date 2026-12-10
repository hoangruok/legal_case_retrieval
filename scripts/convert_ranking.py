import argparse
import csv
import hashlib
import math
from pathlib import Path

from scripts.bm25 import write_json, write_ranking
from scripts.evaluate import read_csv, read_json, validate_split
from scripts.lecard import DEFAULT_SPLIT, json_hash, numeric_id


def read_scores(path: Path):
    if path.suffix.lower() == ".csv":
        rows = read_csv(path, ("query_id", "candidate_id", "score"))
    else:
        raw = read_json(path)
        if not isinstance(raw, dict):
            raise ValueError("Expected a JSON mapping query_id to candidate scores")
        rows = []
        for qid, candidates in raw.items():
            if not isinstance(candidates, dict):
                raise ValueError(
                    "Rank-only lists are insufficient; export actual candidate scores"
                )
            rows.extend({"query_id": qid, "candidate_id": cid, "score": score}
                        for cid, score in candidates.items())
    scores = {}
    for row in rows:
        qid = numeric_id(row["query_id"])
        cid = numeric_id(row["candidate_id"])
        score = float(row["score"])
        if not math.isfinite(score):
            raise ValueError(f"Non-finite score: {qid}/{cid}")
        if cid in scores.setdefault(qid, {}):
            raise ValueError(f"Duplicate pair: {qid}/{cid}")
        scores[qid][cid] = score
    return scores


def convert(scores, query_ids, pool):
    rows = []
    for qid in query_ids:
        expected = pool[qid]
        if len(set(expected)) != len(expected):
            raise ValueError(f"Duplicate candidate in manifest: {qid}")
        missing = set(expected) - set(scores.get(qid, {}))
        if missing:
            examples = sorted(missing, key=int)[:5]
            raise ValueError(f"Missing model scores: {qid}: {examples}")
        ranked = sorted(expected, key=lambda cid: (-scores[qid][cid], int(cid)))
        rows.extend({
            "query_id": qid, "candidate_id": cid,
            "rank": rank, "score": scores[qid][cid],
        } for rank, cid in enumerate(ranked, start=1))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export model scores to shared ranking."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--subset", choices=("dev", "test"), default="dev")
    parser.add_argument("--mode", choices=("easy", "hard"), default="easy")
    parser.add_argument("--method", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        split = read_json(args.split)
        query_ids = validate_split(split, args.subset)
        manifest = read_json(args.manifest)
        if manifest["split_sha256"] != json_hash(split):
            raise ValueError("Manifest uses a different split")
        rows = convert(read_scores(args.input), query_ids, manifest["pools"][args.mode])
        args.output_dir.mkdir(parents=True, exist_ok=False)
        write_ranking(args.output_dir / "ranking.csv", rows)
        write_json(args.output_dir / "metadata.json", {
            "method": args.method,
            "checkpoint": args.checkpoint,
            "subset": args.subset,
            "evaluation_mode": args.mode,
            "query_ids": query_ids,
            "query_count": len(query_ids),
            "split_sha256": json_hash(split),
            "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "source_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
            "score_type": "original_model_score",
            "tie_break": "candidate_id_numeric_ascending",
        })
        print(f"Exported {len(rows)} rows for {len(query_ids)} queries.")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Conversion failed: {error}\n")


if __name__ == "__main__":
    main()
