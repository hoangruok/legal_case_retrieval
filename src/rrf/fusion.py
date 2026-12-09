"""Weighted Reciprocal Rank Fusion (RRF) for combining BM25 and neural rankings."""

from __future__ import annotations

import time
from dataclasses import dataclass

from .schema import RankedItem, RankingMap, ValidationError


@dataclass(frozen=True)
class RRFConfig:
    """Configuration for weighted RRF."""

    k: int = 60
    alpha: float = 0.5
    intersect_candidates: bool = True

    def __post_init__(self) -> None:
        if self.k <= 0:
            raise ValidationError(f"RRF constant k must be > 0, got {self.k}.")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValidationError(f"RRF weight alpha must be in [0, 1], got {self.alpha}.")


@dataclass(frozen=True)
class RRFResult:
    """Output of an RRF fusion run including latency."""

    rankings: RankingMap
    config: RRFConfig
    elapsed_seconds: float


def _re_rank_subset(items: list[RankedItem], allowed: set[str]) -> dict[str, int]:
    """Preserve relative order on allowed candidates and assign 1-based ranks."""
    filtered = [item for item in items if item.candidate_id in allowed]
    return {item.candidate_id: idx for idx, item in enumerate(filtered, start=1)}


def reciprocal_rank_fusion(
    bm25_rankings: RankingMap,
    neural_rankings: RankingMap,
    config: RRFConfig | None = None,
    query_ids: list[str] | None = None,
) -> RRFResult:
    """Fuse BM25 and neural rankings using weighted RRF.

    Formula:
        score(d) = alpha / (k + rank_bm25(d)) + (1 - alpha) / (k + rank_neural(d))
    """
    cfg = config or RRFConfig()
    target_queries = query_ids if query_ids is not None else list(bm25_rankings.keys())
    if not target_queries:
        raise ValidationError("No query IDs provided for RRF.")

    started = time.perf_counter()
    fused: RankingMap = {}

    for qid in target_queries:
        if qid not in bm25_rankings:
            raise ValidationError(f"Query '{qid}' missing in BM25 rankings.")
        if qid not in neural_rankings:
            raise ValidationError(f"Query '{qid}' missing in neural rankings.")

        bm25_items = bm25_rankings[qid]
        neural_items = neural_rankings[qid]
        bm25_set = {item.candidate_id for item in bm25_items}
        neural_set = {item.candidate_id for item in neural_items}

        if cfg.intersect_candidates:
            common = bm25_set & neural_set
            if not common:
                raise ValidationError(
                    f"Query '{qid}' has no overlapping candidates between BM25 and neural."
                )
            bm25_ranks = _re_rank_subset(bm25_items, common)
            neural_ranks = _re_rank_subset(neural_items, common)
            candidates = sorted(common)
            fallback_bm25 = len(common) + 1
            fallback_neural = len(common) + 1
        else:
            bm25_ranks = {item.candidate_id: item.rank for item in bm25_items}
            neural_ranks = {item.candidate_id: item.rank for item in neural_items}
            candidates = sorted(bm25_set | neural_set)
            fallback_bm25 = len(bm25_items) + 1
            fallback_neural = len(neural_items) + 1

        scored: list[tuple[float, int, int, str]] = []
        for cid in candidates:
            r_b = bm25_ranks.get(cid, fallback_bm25)
            r_n = neural_ranks.get(cid, fallback_neural)
            score = (cfg.alpha / (cfg.k + r_b)) + ((1.0 - cfg.alpha) / (cfg.k + r_n))
            scored.append((score, r_n, r_b, cid))

        # Deterministic sort: highest RRF score first, then better neural/bm25 rank, then ID
        scored.sort(key=lambda row: (-row[0], row[1], row[2], row[3]))
        fused[qid] = [
            RankedItem(candidate_id=cid, rank=idx, score=score)
            for idx, (score, _rn, _rb, cid) in enumerate(scored, start=1)
        ]

    elapsed = time.perf_counter() - started
    return RRFResult(rankings=fused, config=cfg, elapsed_seconds=elapsed)


def sweep_alpha(
    bm25_rankings: RankingMap,
    neural_rankings: RankingMap,
    alphas: tuple[float, ...] = (0.25, 0.50, 0.75),
    k: int = 60,
    query_ids: list[str] | None = None,
) -> list[RRFResult]:
    """Run RRF across candidate alpha weights on a split (typically dev)."""
    return [
        reciprocal_rank_fusion(
            bm25_rankings=bm25_rankings,
            neural_rankings=neural_rankings,
            config=RRFConfig(k=k, alpha=alpha),
            query_ids=query_ids,
        )
        for alpha in alphas
    ]
