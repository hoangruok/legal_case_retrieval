"""Unified LeCaRD evaluation metrics (NDCG@10/20/30, MAP, P@5, P@10)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .schema import LabelMap, RankingMap, ValidationError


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
    """Evaluate a ranking map against LeCaRD multi-level labels.

    Args:
        mode: 'easy' keeps only labeled candidates (<=30); 'hard' treats
              unlabeled candidates as relevance 0.
        relevant_threshold: minimum label treated as positive for MAP/P@k.
        gain_mode: 'linear' (matches LeCaRD metrics.py) or 'exp' (2^rel - 1).
    """
    if mode not in ("easy", "hard"):
        raise ValidationError(f"Unsupported evaluation mode '{mode}'. Use 'easy' or 'hard'.")

    target_queries = query_ids if query_ids is not None else list(rankings.keys())
    if not target_queries:
        raise ValidationError("No query IDs to evaluate.")

    ndcg10_list: list[float] = []
    ndcg20_list: list[float] = []
    ndcg30_list: list[float] = []
    map_list: list[float] = []
    p5_list: list[float] = []
    p10_list: list[float] = []
    zero_pos = 0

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

        ideal_rels = sorted(q_labels.values(), reverse=True)
        total_pos = sum(1 for val in q_labels.values() if val >= relevant_threshold)
        if total_pos == 0:
            zero_pos += 1

        ndcg10_list.append(_ndcg_at_k(rels, ideal_rels, 10, gain_mode))
        ndcg20_list.append(_ndcg_at_k(rels, ideal_rels, 20, gain_mode))
        ndcg30_list.append(_ndcg_at_k(rels, ideal_rels, 30, gain_mode))
        map_list.append(_average_precision(rels, total_pos, relevant_threshold))
        p5_list.append(_precision_at_k(rels, 5, relevant_threshold))
        p10_list.append(_precision_at_k(rels, 10, relevant_threshold))

    n = float(len(target_queries))
    return EvaluationSummary(
        method=method,
        mode=mode,
        num_queries=len(target_queries),
        ndcg_10=sum(ndcg10_list) / n,
        ndcg_20=sum(ndcg20_list) / n,
        ndcg_30=sum(ndcg30_list) / n,
        map_score=sum(map_list) / n,
        p_5=sum(p5_list) / n,
        p_10=sum(p10_list) / n,
        zero_positive_queries=zero_pos,
        elapsed_seconds=elapsed_seconds,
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
