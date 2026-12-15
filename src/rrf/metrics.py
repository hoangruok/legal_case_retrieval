"""Unified LeCaRD evaluation metrics (NDCG@10/20/30, MAP, P@5, P@10) and significance tests."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .schema import LabelMap, RankingMap, ValidationError


@dataclass(frozen=True)
class PerQueryMetrics:
    """Detailed retrieval metrics for a single query."""

    query_id: str
    candidate_count: int
    ndcg_10: float
    ndcg_20: float
    ndcg_30: float
    map_score: float
    p_5: float
    p_10: float
    relevant_count: int


@dataclass(frozen=True)
class SignificanceResult:
    """Paired permutation test and bootstrap 95% CI between two systems."""

    mean_diff: float
    p_value: float
    ci95_low: float
    ci95_high: float
    n_queries: int
    n_resamples: int


@dataclass(frozen=True)
class EvaluationSummary:
    """Aggregated retrieval metrics for one method on a query set."""

    method: str
    mode: str
    num_queries: int
    ndcg_10: float
    ndcg_20: float
    ndcg_30: float
    map_score: float
    p_5: float
    p_10: float
    zero_positive_queries: int
    elapsed_seconds: float | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "mode": self.mode,
            "num_queries": self.num_queries,
            "ndcg@10": round(self.ndcg_10, 6),
            "ndcg@20": round(self.ndcg_20, 6),
            "ndcg@30": round(self.ndcg_30, 6),
            "map": round(self.map_score, 6),
            "p@5": round(self.p_5, 6),
            "p@10": round(self.p_10, 6),
            "zero_positive_queries": self.zero_positive_queries,
            "elapsed_seconds": (
                round(self.elapsed_seconds, 6)
                if self.elapsed_seconds is not None
                else None
            ),
        }


def _gain(rel: int, gain_mode: str) -> float:
    if gain_mode == "linear":
        return float(rel)
    if gain_mode == "exp":
        return float((2**rel) - 1)
    raise ValidationError(f"Unsupported gain_mode '{gain_mode}'. Use 'linear' or 'exp'.")


def _ndcg_at_k(rels: list[int], ideal_rels: list[int], k: int, gain_mode: str) -> float:
    dcg = sum(
        _gain(rel, gain_mode) / math.log2(rank + 1)
        for rank, rel in enumerate(rels[:k], start=1)
        if rel > 0
    )
    idcg = sum(
        _gain(rel, gain_mode) / math.log2(rank + 1)
        for rank, rel in enumerate(ideal_rels[:k], start=1)
        if rel > 0
    )
    return (dcg / idcg) if idcg > 0.0 else 0.0


def _average_precision(rels: list[int], total_positives: int, threshold: int) -> float:
    if total_positives == 0:
        return 0.0
    hits = 0
    precisions: list[float] = []
    for rank, rel in enumerate(rels, start=1):
        if rel >= threshold:
            hits += 1
            precisions.append(hits / rank)
    return sum(precisions) / total_positives


def _precision_at_k(rels: list[int], k: int, threshold: int) -> float:
    if k <= 0:
        return 0.0
    top = rels[:k]
    return sum(1 for rel in top if rel >= threshold) / float(k)


def evaluate_per_query(
    rankings: RankingMap,
    labels: LabelMap,
    query_ids: list[str] | None = None,
    mode: str = "easy",
    relevant_threshold: int = 3,
    gain_mode: str = "linear",
) -> list[PerQueryMetrics]:
    """Compute per-query retrieval metrics matching scripts/evaluate.py."""
    if mode not in ("easy", "hard"):
        raise ValidationError(f"Unsupported evaluation mode '{mode}'. Use 'easy' or 'hard'.")

    target_queries = query_ids if query_ids is not None else list(rankings.keys())
    if not target_queries:
        raise ValidationError("No query IDs to evaluate.")

    rows: list[PerQueryMetrics] = []
    for qid in target_queries:
        if qid not in rankings:
            raise ValidationError(f"Query '{qid}' missing from rankings.")
        if qid not in labels:
            raise ValidationError(f"Query '{qid}' missing from labels.")

        q_labels = labels[qid]
        ranked_items = rankings[qid]
        if mode == "easy":
            rels = [
                q_labels[item.candidate_id]
                for item in ranked_items
                if item.candidate_id in q_labels
            ]
        else:
            rels = [q_labels.get(item.candidate_id, 0) for item in ranked_items]

        ideal_rels = sorted(rels, reverse=True)
        total_pos = sum(1 for val in rels if val >= relevant_threshold)
        rows.append(
            PerQueryMetrics(
                query_id=qid,
                candidate_count=len(rels),
                ndcg_10=_ndcg_at_k(rels, ideal_rels, 10, gain_mode),
                ndcg_20=_ndcg_at_k(rels, ideal_rels, 20, gain_mode),
                ndcg_30=_ndcg_at_k(rels, ideal_rels, 30, gain_mode),
                map_score=_average_precision(rels, total_pos, relevant_threshold),
                p_5=_precision_at_k(rels, 5, relevant_threshold),
                p_10=_precision_at_k(rels, 10, relevant_threshold),
                relevant_count=total_pos,
            )
        )
    return rows


def evaluate_rankings(
    rankings: RankingMap,
    labels: LabelMap,
    method: str,
    query_ids: list[str] | None = None,
    mode: str = "easy",
    relevant_threshold: int = 3,
    gain_mode: str = "linear",
    elapsed_seconds: float | None = None,
) -> EvaluationSummary:
    """Evaluate a ranking map against LeCaRD multi-level labels."""
    per_query = evaluate_per_query(
        rankings=rankings,
        labels=labels,
        query_ids=query_ids,
        mode=mode,
        relevant_threshold=relevant_threshold,
        gain_mode=gain_mode,
    )
    n = float(len(per_query))
    return EvaluationSummary(
        method=method,
        mode=mode,
        num_queries=len(per_query),
        ndcg_10=sum(r.ndcg_10 for r in per_query) / n,
        ndcg_20=sum(r.ndcg_20 for r in per_query) / n,
        ndcg_30=sum(r.ndcg_30 for r in per_query) / n,
        map_score=sum(r.map_score for r in per_query) / n,
        p_5=sum(r.p_5 for r in per_query) / n,
        p_10=sum(r.p_10 for r in per_query) / n,
        zero_positive_queries=sum(1 for r in per_query if r.relevant_count == 0),
        elapsed_seconds=elapsed_seconds,
    )


def paired_permutation_test(
    scores_a: list[float],
    scores_b: list[float],
    n_resamples: int = 10000,
    seed: int = 42,
) -> SignificanceResult:
    """Two-sided paired randomization test and bootstrap 95% CI for mean(A - B)."""
    if len(scores_a) != len(scores_b) or not scores_a:
        raise ValidationError("scores_a and scores_b must be non-empty and equal length.")
    if n_resamples < 100:
        raise ValidationError("n_resamples must be >= 100.")

    n = len(scores_a)
    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    observed = sum(diffs) / n
    abs_obs = abs(observed)

    rng = random.Random(seed)
    extreme_count = 0
    boot_means: list[float] = []

    for _ in range(n_resamples):
        perm_sum = 0.0
        boot_sum = 0.0
        for idx in range(n):
            perm_sum += diffs[idx] if rng.random() < 0.5 else -diffs[idx]
            boot_sum += diffs[rng.randrange(n)]
        if abs(perm_sum / n) >= abs_obs - 1e-12:
            extreme_count += 1
        boot_means.append(boot_sum / n)

    boot_means.sort()
    low_idx = max(0, int(0.025 * n_resamples))
    high_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    p_value = (extreme_count + 1.0) / (n_resamples + 1.0)
    if abs_obs <= 1e-12:
        p_value = 1.0

    return SignificanceResult(
        mean_diff=observed,
        p_value=p_value,
        ci95_low=boot_means[low_idx],
        ci95_high=boot_means[high_idx],
        n_queries=n,
        n_resamples=n_resamples,
    )


def format_markdown_table(summaries: list[EvaluationSummary]) -> str:
    """Format multiple evaluation summaries into a Markdown comparison table."""
    lines = [
        "| Method | Mode | Queries | NDCG@10 | NDCG@20 | NDCG@30 | MAP | P@5 | P@10 | Latency (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in summaries:
        lat = f"{s.elapsed_seconds:.4f}" if s.elapsed_seconds is not None else "-"
        lines.append(
            f"| {s.method} | {s.mode} | {s.num_queries} | "
            f"{s.ndcg_10:.4f} | {s.ndcg_20:.4f} | {s.ndcg_30:.4f} | "
            f"{s.map_score:.4f} | {s.p_5:.4f} | {s.p_10:.4f} | {lat} |"
        )
    return "\n".join(lines)
