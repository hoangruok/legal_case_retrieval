"""CLI to evaluate 3-way weighted RRF (BM25 + LEAD + KELLER) under group protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rrf.fusion import multi_rrf
from src.rrf.metrics import (
    EvaluationSummary,
    evaluate_per_query,
    evaluate_rankings,
    format_markdown_table,
    paired_permutation_test,
)
from src.rrf.schema import (
    file_sha256,
    load_candidate_pools,
    load_labels,
    load_rankings,
    load_split_ids,
    save_rankings_csv,
    validate_rankings,
)


def _parse_weight_triplet(raw: str) -> tuple[float, float, float]:
    parts = [float(x.strip()) for x in raw.split(",")]
    if len(parts) != 3:
        raise ValueError(f"Expected 3 comma-separated weights, got '{raw}'")
    return (parts[0], parts[1], parts[2])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 3-way RRF on BM25 + LEAD + KELLER.")
    parser.add_argument("--bm25", type=Path, required=True)
    parser.add_argument("--lead", type=Path, required=True)
    parser.add_argument("--keller", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument(
        "--split-file", type=Path, default=ROOT / "splits" / "lecard_split_seed42.json"
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "splits" / "lecard_candidate_pools.json"
    )
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument("--mode", choices=("easy", "hard"), default="easy")
    parser.add_argument("--k", type=int, default=60)
    parser.add_argument(
        "--weight-grid",
        nargs="+",
        default=[
            "0.00,0.25,0.75",
            "0.00,0.50,0.50",
            "0.00,0.75,0.25",
            "0.25,0.00,0.75",
            "0.25,0.25,0.50",
            "0.25,0.50,0.25",
            "0.25,0.75,0.00",
            "0.50,0.00,0.50",
            "0.50,0.25,0.25",
            "0.50,0.50,0.00",
            "0.75,0.00,0.25",
            "0.75,0.25,0.00",
            "0.3333,0.3333,0.3334",
            "0.10,0.30,0.60",
        ],
        help="Comma-separated weight triplets w_bm25,w_lead,w_keller",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "rrf" / "bm25_lead_keller")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    query_ids = load_split_ids(args.split_file, args.split)
    labels = load_labels(args.labels)
    pool = load_candidate_pools(args.manifest, mode=args.mode)

    bm25 = load_rankings(args.bm25)
    lead = load_rankings(args.lead)
    keller = load_rankings(args.keller)

    for rmap in (bm25, lead, keller):
        validate_rankings(rmap, expected_query_ids=query_ids, candidate_pool=pool, require_exact_query_match=False)

    summaries: list[EvaluationSummary] = [
        evaluate_rankings(bm25, labels, method="BM25", query_ids=query_ids, mode=args.mode),
        evaluate_rankings(lead, labels, method="LEAD", query_ids=query_ids, mode=args.mode),
        evaluate_rankings(keller, labels, method="KELLER", query_ids=query_ids, mode=args.mode),
    ]

    best_weights = None
    best_run = None
    best_ndcg10 = -1.0

    for raw_w in args.weight_grid:
        w = _parse_weight_triplet(raw_w)
        run = multi_rrf(
            ranking_maps=[bm25, lead, keller],
            weights=list(w),
            k=args.k,
            query_ids=query_ids,
            candidate_pool=pool,
        )
        tag = f"RRF3({w[0]:.2f},{w[1]:.2f},{w[2]:.2f})"
        summary = evaluate_rankings(
            run.rankings,
            labels,
            method=tag,
            query_ids=query_ids,
            mode=args.mode,
            elapsed_seconds=run.elapsed_seconds,
        )
        summaries.append(summary)
        if summary.ndcg_10 > best_ndcg10:
            best_ndcg10 = summary.ndcg_10
            best_weights = w
            best_run = run

    args.out_dir.mkdir(parents=True, exist_ok=True)
    md = format_markdown_table(summaries)
    (args.out_dir / f"summary_{args.split}.md").write_text(md + "\n", encoding="utf-8")

    if best_run is not None and best_weights is not None:
        run_dir = args.out_dir / args.mode
        run_dir.mkdir(parents=True, exist_ok=True)
        save_rankings_csv(best_run.rankings, run_dir / "ranking.csv")

        split_data = json.loads(args.split_file.read_text(encoding="utf-8-sig"))
        split_sha = hashlib.sha256(
            json.dumps(split_data, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        meta = {
            "method": "RRF3(BM25+LEAD+KELLER)",
            "algorithm_source": "Cormack, Clarke, & Buettcher (SIGIR 2009) - 3-way Weighted RRF",
            "k": args.k,
            "weights": {
                "bm25": best_weights[0],
                "lead": best_weights[1],
                "keller": best_weights[2],
            },
            "subset": args.split,
            "evaluation_mode": args.mode,
            "query_ids": query_ids,
            "query_count": len(query_ids),
            "ranking_rows": sum(len(v) for v in best_run.rankings.values()),
            "elapsed_seconds": round(best_run.elapsed_seconds, 6),
            "trainable_parameters": 0,
            "hardware": "CPU",
            "tie_break": "candidate_id_numeric_ascending",
            "split_sha256": split_sha,
            "manifest_sha256": file_sha256(args.manifest),
            "bm25_sha256": file_sha256(args.bm25),
            "lead_sha256": file_sha256(args.lead),
            "keller_sha256": file_sha256(args.keller),
        }
        (run_dir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

        pq_best = evaluate_per_query(best_run.rankings, labels, query_ids=query_ids, mode=args.mode)
        pq_keller = evaluate_per_query(keller, labels, query_ids=query_ids, mode=args.mode)
        pq_lead = evaluate_per_query(lead, labels, query_ids=query_ids, mode=args.mode)
        pq_bm25 = evaluate_per_query(bm25, labels, query_ids=query_ids, mode=args.mode)
        sig = {
            "RRF3_vs_KELLER": {
                "ndcg@10": paired_permutation_test([r.ndcg_10 for r in pq_best], [x.ndcg_10 for x in pq_keller]).__dict__,
                "map": paired_permutation_test([r.map_score for r in pq_best], [x.map_score for x in pq_keller]).__dict__,
            },
            "RRF3_vs_LEAD": {
                "ndcg@10": paired_permutation_test([r.ndcg_10 for r in pq_best], [x.ndcg_10 for x in pq_lead]).__dict__,
                "map": paired_permutation_test([r.map_score for r in pq_best], [x.map_score for x in pq_lead]).__dict__,
            },
            "RRF3_vs_BM25": {
                "ndcg@10": paired_permutation_test([r.ndcg_10 for r in pq_best], [x.ndcg_10 for x in pq_bm25]).__dict__,
                "map": paired_permutation_test([r.map_score for r in pq_best], [x.map_score for x in pq_bm25]).__dict__,
            },
        }
        (args.out_dir / f"significance_{args.split}_{args.mode}.json").write_text(
            json.dumps(sig, indent=2) + "\n", encoding="utf-8"
        )
        (args.out_dir / "selection.json").write_text(
            json.dumps(
                {
                    "split": args.split,
                    "selected_weights": list(best_weights),
                    "best_ndcg@10": round(best_ndcg10, 6),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    print(md)
    if best_weights is not None:
        print(f"\nBest 3-way weights on {args.split}: {best_weights} (NDCG@10={best_ndcg10:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
