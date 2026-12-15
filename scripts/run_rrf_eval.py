"""CLI to validate rankings, sweep RRF or Score Fusion, run significance tests, and export artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rrf.fusion import (
    RRFResult,
    build_rrf_metadata,
    sweep_alpha,
)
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run weighted RRF or Min-Max Score Fusion on BM25 + Neural rankings."
    )
    parser.add_argument("--bm25", type=Path, required=True, help="BM25 ranking file (.csv or .json)")
    parser.add_argument(
        "--neural",
        type=Path,
        required=True,
        help="Neural ranking/score file (4-col CSV, 3-col KELLER CSV, or LEAD JSON)",
    )
    parser.add_argument("--labels", type=Path, required=True, help="LeCaRD label_top30_dict.json")
    parser.add_argument(
        "--split-file",
        type=Path,
        default=ROOT / "splits" / "lecard_split_seed42.json",
        help="Path to split JSON file",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional candidate pool manifest (e.g., splits/lecard_candidate_pools.json)",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test", "train", "all"),
        default="dev",
        help="Target split to validate and evaluate",
    )
    parser.add_argument(
        "--fusion-method",
        choices=("rrf", "score"),
        default="rrf",
        help="Fusion algorithm: 'rrf' (rank-based) or 'score' (Min-Max score-based)",
    )
    parser.add_argument("--k", type=int, default=60, help="RRF constant k (default: 60)")
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.25, 0.50, 0.75],
        help="Alpha weights for BM25 (default: 0.25 0.50 0.75)",
    )
    parser.add_argument(
        "--mode",
        choices=("easy", "hard", "both"),
        default="easy",
        help="Evaluation mode (default: easy)",
    )
    parser.add_argument(
        "--a-name",
        type=str,
        default="BM25",
        help="Display name for first ranking system (default: BM25)",
    )
    parser.add_argument(
        "--neural-name",
        type=str,
        default="Neural",
        help="Display name for second ranking system (e.g., KELLER or LEAD)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "results" / "rrf",
        help="Directory to write fused rankings, metadata, and summary tables",
    )
    return parser.parse_args(argv)


def _save_summary_csv(summaries: list[EvaluationSummary], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "method",
        "mode",
        "num_queries",
        "ndcg@10",
        "ndcg@20",
        "ndcg@30",
        "map",
        "p@5",
        "p@10",
        "zero_positive_queries",
        "elapsed_seconds",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            writer.writerow(summary.as_dict())


def _save_per_query_comparison(
    *,
    bm25_pq,
    neural_pq,
    rrf_pq,
    neural_name: str,
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "query_id",
        "candidate_count",
        "bm25_ndcg@10",
        f"{neural_name.lower()}_ndcg@10",
        "rrf_ndcg@10",
        "delta_ndcg@10_vs_neural",
        "delta_ndcg@10_vs_bm25",
        "bm25_map",
        f"{neural_name.lower()}_map",
        "rrf_map",
        "delta_map_vs_neural",
        "bm25_p@5",
        f"{neural_name.lower()}_p@5",
        "rrf_p@5",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for b, n, r in zip(bm25_pq, neural_pq, rrf_pq):
            writer.writerow(
                {
                    "query_id": r.query_id,
                    "candidate_count": r.candidate_count,
                    "bm25_ndcg@10": round(b.ndcg_10, 6),
                    f"{neural_name.lower()}_ndcg@10": round(n.ndcg_10, 6),
                    "rrf_ndcg@10": round(r.ndcg_10, 6),
                    "delta_ndcg@10_vs_neural": round(r.ndcg_10 - n.ndcg_10, 6),
                    "delta_ndcg@10_vs_bm25": round(r.ndcg_10 - b.ndcg_10, 6),
                    "bm25_map": round(b.map_score, 6),
                    f"{neural_name.lower()}_map": round(n.map_score, 6),
                    "rrf_map": round(r.map_score, 6),
                    "delta_map_vs_neural": round(r.map_score - n.map_score, 6),
                    "bm25_p@5": round(b.p_5, 6),
                    f"{neural_name.lower()}_p@5": round(n.p_5, 6),
                    "rrf_p@5": round(r.p_5, 6),
                }
            )


def _save_significance_report(
    *,
    bm25_pq,
    neural_pq,
    fused_pq,
    a_name: str,
    neural_name: str,
    fusion_label: str,
    path: Path,
) -> dict[str, object]:
    comparisons = {
        f"{fusion_label}_vs_{neural_name}": {
            "ndcg@10": paired_permutation_test(
                [r.ndcg_10 for r in fused_pq], [n.ndcg_10 for n in neural_pq]
            ).__dict__,
            "map": paired_permutation_test(
                [r.map_score for r in fused_pq], [n.map_score for n in neural_pq]
            ).__dict__,
        },
        f"{fusion_label}_vs_{a_name}": {
            "ndcg@10": paired_permutation_test(
                [r.ndcg_10 for r in fused_pq], [b.ndcg_10 for b in bm25_pq]
            ).__dict__,
            "map": paired_permutation_test(
                [r.map_score for r in fused_pq], [b.map_score for b in bm25_pq]
            ).__dict__,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(comparisons, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return comparisons


def _export_run_dir(
    *,
    run: RRFResult,
    out_dir: Path,
    a_name: str,
    neural_name: str,
    subset: str,
    mode: str,
    query_ids: list[str],
    bm25_path: Path,
    neural_path: Path,
    split_path: Path,
    manifest_path: Path | None,
    fusion_method: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_rankings_csv(run.rankings, out_dir / "ranking.csv")
    metadata = build_rrf_metadata(
        result=run,
        neural_name=neural_name,
        subset=subset,
        mode=mode,
        query_ids=query_ids,
        bm25_path=bm25_path,
        neural_path=neural_path,
        split_path=split_path,
        manifest_path=manifest_path,
        fusion_method=fusion_method,
        system_a_name=a_name,
    )
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    query_ids = load_split_ids(args.split_file, args.split)
    labels = load_labels(args.labels)

    bm25_rankings = load_rankings(args.bm25)
    neural_rankings = load_rankings(args.neural)

    modes = ["easy", "hard"] if args.mode == "both" else [args.mode]
    summaries: list[EvaluationSummary] = []

    best_alpha: float | None = None
    best_ndcg10 = -1.0

    for mode in modes:
        pool = (
            load_candidate_pools(args.manifest, mode=mode)
            if args.manifest is not None
            else None
        )
        validate_rankings(
            bm25_rankings,
            expected_query_ids=query_ids,
            candidate_pool=pool,
            require_exact_query_match=False,
            verify_score_order=True,
        )
        validate_rankings(
            neural_rankings,
            expected_query_ids=query_ids,
            candidate_pool=pool,
            require_exact_query_match=False,
            verify_score_order=True,
        )

        bm25_sum = evaluate_rankings(
            bm25_rankings, labels, method=args.a_name, query_ids=query_ids, mode=mode
        )
        neural_sum = evaluate_rankings(
            neural_rankings, labels, method=args.neural_name, query_ids=query_ids, mode=mode
        )
        summaries.extend([bm25_sum, neural_sum])

        runs = sweep_alpha(
            bm25_rankings=bm25_rankings,
            neural_rankings=neural_rankings,
            alphas=tuple(args.alphas),
            k=args.k,
            query_ids=query_ids,
            candidate_pool=pool,
            method=args.fusion_method,
        )

        mode_best_run: RRFResult | None = None
        mode_best_ndcg = -1.0
        for run in runs:
            if args.fusion_method == "score":
                tag = f"ScoreFusion(alpha={run.config.alpha:.2f})"
            else:
                tag = f"RRF(k={run.config.k},alpha={run.config.alpha:.2f})"
            summary = evaluate_rankings(
                run.rankings,
                labels,
                method=tag,
                query_ids=query_ids,
                mode=mode,
                elapsed_seconds=run.elapsed_seconds,
            )
            summaries.append(summary)
            alpha_slug = f"{run.config.alpha:.2f}".replace(".", "")
            _export_run_dir(
                run=run,
                out_dir=args.out_dir / "runs" / f"alpha_{alpha_slug}" / mode,
                a_name=args.a_name,
                neural_name=args.neural_name,
                subset=args.split,
                mode=mode,
                query_ids=query_ids,
                bm25_path=args.bm25,
                neural_path=args.neural,
                split_path=args.split_file,
                manifest_path=args.manifest,
                fusion_method=args.fusion_method,
            )
            if summary.ndcg_10 > mode_best_ndcg:
                mode_best_ndcg = summary.ndcg_10
                mode_best_run = run
            if mode == modes[0] and summary.ndcg_10 > best_ndcg10:
                best_ndcg10 = summary.ndcg_10
                best_alpha = run.config.alpha

        if mode_best_run is not None:
            _export_run_dir(
                run=mode_best_run,
                out_dir=args.out_dir / mode,
                a_name=args.a_name,
                neural_name=args.neural_name,
                subset=args.split,
                mode=mode,
                query_ids=query_ids,
                bm25_path=args.bm25,
                neural_path=args.neural,
                split_path=args.split_file,
                manifest_path=args.manifest,
                fusion_method=args.fusion_method,
            )
            bm25_pq = evaluate_per_query(bm25_rankings, labels, query_ids=query_ids, mode=mode)
            neural_pq = evaluate_per_query(
                neural_rankings, labels, query_ids=query_ids, mode=mode
            )
            fused_pq = evaluate_per_query(
                mode_best_run.rankings, labels, query_ids=query_ids, mode=mode
            )
            _save_per_query_comparison(
                bm25_pq=bm25_pq,
                neural_pq=neural_pq,
                rrf_pq=fused_pq,
                neural_name=args.neural_name,
                path=args.out_dir / f"per_query_comparison_{args.split}_{mode}.csv",
            )
            fusion_label = (
                f"ScoreFusion(alpha={mode_best_run.config.alpha:.2f})"
                if args.fusion_method == "score"
                else f"RRF(alpha={mode_best_run.config.alpha:.2f})"
            )
            _save_significance_report(
                bm25_pq=bm25_pq,
                neural_pq=neural_pq,
                fused_pq=fused_pq,
                a_name=args.a_name,
                neural_name=args.neural_name,
                fusion_label=fusion_label,
                path=args.out_dir / f"significance_{args.split}_{mode}.json",
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _save_summary_csv(summaries, args.out_dir / f"summary_{args.split}.csv")
    markdown = format_markdown_table(summaries)
    (args.out_dir / f"summary_{args.split}.md").write_text(markdown + "\n", encoding="utf-8")

    if best_alpha is not None:
        selection = {
            "fusion_method": args.fusion_method,
            "a_name": args.a_name,
            "neural_name": args.neural_name,
            "split": args.split,
            "selection_metric": f"{modes[0]}_ndcg@10",
            "k": None if args.fusion_method == "score" else args.k,
            "alphas_tested": list(args.alphas),
            "selected_alpha": best_alpha,
            "best_ndcg@10": round(best_ndcg10, 6),
            "input_sha256": {
                "run_a": file_sha256(args.bm25),
                "run_b": file_sha256(args.neural),
                "labels": file_sha256(args.labels),
            },
        }
        (args.out_dir / "selection.json").write_text(
            json.dumps(selection, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    print(markdown)
    if best_alpha is not None:
        print(f"\nBest alpha on {args.split} ({modes[0]} NDCG@10={best_ndcg10:.4f}): {best_alpha:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
