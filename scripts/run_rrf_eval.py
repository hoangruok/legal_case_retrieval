"""CLI to validate rankings, sweep or run RRF, and export comparison tables."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.rrf.fusion import RRFConfig, reciprocal_rank_fusion, sweep_alpha
from src.rrf.metrics import EvaluationSummary, evaluate_rankings, format_markdown_table
from src.rrf.schema import (
    load_labels,
    load_rankings,
    load_split_ids,
    save_rankings_csv,
    save_rankings_json,
    validate_rankings,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run weighted RRF on BM25 + Neural rankings and evaluate on LeCaRD."
    )
    parser.add_argument("--bm25", type=Path, required=True, help="BM25 ranking file (.json or .csv)")
    parser.add_argument("--neural", type=Path, required=True, help="Neural ranking file (.json or .csv)")
    parser.add_argument("--labels", type=Path, required=True, help="LeCaRD label_top30_dict.json")
    parser.add_argument(
        "--split-file",
        type=Path,
        default=ROOT / "splits" / "lecard_split_seed42.json",
        help="Path to split JSON file",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test", "train", "all"),
        default="dev",
        help="Target split to validate and evaluate",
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
        default="both",
        help="Evaluation mode (default: both)",
    )
    parser.add_argument(
        "--neural-name",
        type=str,
        default="Neural",
        help="Display name for neural model (e.g., LEAD or CaseEncoder)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "result" / "rrf",
        help="Directory to write fused rankings and summary tables",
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


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    query_ids = load_split_ids(args.split_file, args.split)
    labels = load_labels(args.labels)

    bm25_rankings = load_rankings(args.bm25)
    neural_rankings = load_rankings(args.neural)

    validate_rankings(bm25_rankings, expected_query_ids=query_ids, require_exact_query_match=False)
    validate_rankings(neural_rankings, expected_query_ids=query_ids, require_exact_query_match=False)

    modes = ["easy", "hard"] if args.mode == "both" else [args.mode]
    summaries: list[EvaluationSummary] = []

    for mode in modes:
        summaries.append(
            evaluate_rankings(bm25_rankings, labels, method="BM25", query_ids=query_ids, mode=mode)
        )
        summaries.append(
            evaluate_rankings(
                neural_rankings, labels, method=args.neural_name, query_ids=query_ids, mode=mode
            )
        )

    rrf_runs = sweep_alpha(
        bm25_rankings=bm25_rankings,
        neural_rankings=neural_rankings,
        alphas=tuple(args.alphas),
        k=args.k,
        query_ids=query_ids,
    )

    best_alpha = None
    best_ndcg10 = -1.0
    for run in rrf_runs:
        alpha_tag = f"RRF(k={run.config.k},alpha={run.config.alpha:.2f})"
        for mode in modes:
            summary = evaluate_rankings(
                run.rankings,
                labels,
                method=alpha_tag,
                query_ids=query_ids,
                mode=mode,
                elapsed_seconds=run.elapsed_seconds,
            )
            summaries.append(summary)
            if mode == modes[0] and summary.ndcg_10 > best_ndcg10:
                best_ndcg10 = summary.ndcg_10
                best_alpha = run.config.alpha

        alpha_slug = f"{run.config.alpha:.2f}".replace(".", "")
        save_rankings_csv(
            run.rankings,
            args.out_dir / f"rrf_{args.split}_alpha{alpha_slug}.csv",
        )
        save_rankings_json(
            run.rankings,
            args.out_dir / f"rrf_{args.split}_alpha{alpha_slug}.json",
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    _save_summary_csv(summaries, args.out_dir / f"summary_{args.split}.csv")
    markdown = format_markdown_table(summaries)
    (args.out_dir / f"summary_{args.split}.md").write_text(markdown + "\n", encoding="utf-8")

    print(markdown)
    if best_alpha is not None:
        print(f"\nBest alpha on {args.split} ({modes[0]} NDCG@10={best_ndcg10:.4f}): {best_alpha:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
