"""Weighted Reciprocal Rank Fusion (RRF), N-way RRF, and Min-Max Score Fusion."""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

from .schema import (
    PoolMap,
    RankedItem,
    RankingMap,
    ValidationError,
    file_sha256,
    numeric_sort_key,
)


@dataclass(frozen=True)
class RRFConfig:
    """Configuration for weighted RRF or normalized score fusion."""

    k: int = 60
    alpha: float = 0.5
    intersect_candidates: bool = True

    def __post_init__(self) -> None:
        if self.k <= 0:
            raise ValidationError(f"RRF constant k must be > 0, got {self.k}.")
        if not 0.0 <= self.alpha <= 1.0:
            raise ValidationError(f"Weight alpha must be in [0, 1], got {self.alpha}.")


@dataclass(frozen=True)
class RRFResult:
    """Output of a fusion run including latency."""

    rankings: RankingMap
    config: RRFConfig
    elapsed_seconds: float


def _re_rank_subset(items: list[RankedItem], allowed: set[str]) -> dict[str, int]:
    """Preserve relative order on allowed candidates and assign 1-based ranks."""
    filtered = [item for item in items if item.candidate_id in allowed]
    return {item.candidate_id: idx for idx, item in enumerate(filtered, start=1)}


def _resolve_candidates(
    ranking_maps: list[RankingMap],
    qid: str,
    candidate_pool: PoolMap | None,
    intersect_candidates: bool,
) -> list[str]:
    """Determine the canonical sorted candidate list for a query across systems."""
    sets = []
    for rmap in ranking_maps:
        if qid not in rmap:
            raise ValidationError(f"Query '{qid}' missing in input rankings.")
        sets.append({item.candidate_id for item in rmap[qid]})

    if candidate_pool is not None:
        if qid not in candidate_pool:
            raise ValidationError(f"Query '{qid}' missing in candidate_pool.")
        target_set = set(candidate_pool[qid])
        for idx, cset in enumerate(sets):
            missing = target_set - cset
            if missing:
                raise ValidationError(
                    f"System #{idx} missing pool candidates for query '{qid}': "
                    f"{sorted(missing, key=numeric_sort_key)[:5]}"
                )
        return sorted(target_set, key=numeric_sort_key)

    if intersect_candidates:
        common = set.intersection(*sets)
        if not common:
            raise ValidationError(
                f"Query '{qid}' has no overlapping candidates across systems."
            )
        return sorted(common, key=numeric_sort_key)

    return sorted(set.union(*sets), key=numeric_sort_key)


def _minmax_normalize(items: list[RankedItem], allowed: set[str]) -> dict[str, float]:
    """Normalize finite scores within a query to [0, 1] via Min-Max scaling."""
    filtered = [item for item in items if item.candidate_id in allowed]
    scores: dict[str, float] = {}
    for item in filtered:
        if item.score is None or not math.isfinite(item.score):
            raise ValidationError(
                f"Score fusion requires finite scores; missing/invalid for '{item.candidate_id}'."
            )
        scores[item.candidate_id] = float(item.score)

    if not scores:
        return {}
    lo = min(scores.values())
    hi = max(scores.values())
    span = hi - lo
    if span <= 0.0:
        return {cid: 0.0 for cid in scores}
    return {cid: (val - lo) / span for cid, val in scores.items()}


def reciprocal_rank_fusion(
    bm25_rankings: RankingMap,
    neural_rankings: RankingMap,
    config: RRFConfig | None = None,
    query_ids: list[str] | None = None,
    candidate_pool: PoolMap | None = None,
) -> RRFResult:
    """Fuse BM25 and neural rankings using weighted RRF.

    Formula:
        score(d) = alpha / (k + rank_bm25(d)) + (1 - alpha) / (k + rank_neural(d))
    """
    cfg = config or RRFConfig()
    return multi_rrf(
        ranking_maps=[bm25_rankings, neural_rankings],
        weights=[cfg.alpha, 1.0 - cfg.alpha],
        k=cfg.k,
        intersect_candidates=cfg.intersect_candidates,
        query_ids=query_ids,
        candidate_pool=candidate_pool,
        config_override=cfg,
    )


def multi_rrf(
    ranking_maps: list[RankingMap],
    weights: list[float] | None = None,
    k: int = 60,
    intersect_candidates: bool = True,
    query_ids: list[str] | None = None,
    candidate_pool: PoolMap | None = None,
    config_override: RRFConfig | None = None,
) -> RRFResult:
    """Fuse N >= 2 ranking lists using weighted RRF."""
    if len(ranking_maps) < 2:
        raise ValidationError("multi_rrf requires at least 2 ranking maps.")
    if k <= 0:
        raise ValidationError(f"RRF constant k must be > 0, got {k}.")
    if weights is None:
        w = [1.0 / len(ranking_maps)] * len(ranking_maps)
    else:
        if len(weights) != len(ranking_maps):
            raise ValidationError("weights length must match ranking_maps length.")
        if any(val < 0.0 for val in weights) or sum(weights) <= 0.0:
            raise ValidationError("weights must be non-negative and sum > 0.")
        total = sum(weights)
        w = [val / total for val in weights]

    target_queries = query_ids if query_ids is not None else list(ranking_maps[0].keys())
    if not target_queries:
        raise ValidationError("No query IDs provided for RRF.")

    started = time.perf_counter()
    fused: RankingMap = {}

    for qid in target_queries:
        candidates = _resolve_candidates(
            ranking_maps, qid, candidate_pool, intersect_candidates
        )
        cand_set = set(candidates)
        rank_dicts = [_re_rank_subset(rmap[qid], cand_set) for rmap in ranking_maps]
        fallback = len(candidates) + 1

        scored: list[tuple[float, str]] = []
        for cid in candidates:
            score = math.fsum(
                weight / (k + rdict.get(cid, fallback))
                for weight, rdict in zip(w, rank_dicts)
            )
            scored.append((score, cid))

        scored.sort(key=lambda row: (-row[0], numeric_sort_key(row[1])))
        fused[qid] = [
            RankedItem(candidate_id=cid, rank=idx, score=score)
            for idx, (score, cid) in enumerate(scored, start=1)
        ]

    elapsed = time.perf_counter() - started
    cfg = config_override or RRFConfig(k=k, alpha=w[0], intersect_candidates=intersect_candidates)
    return RRFResult(rankings=fused, config=cfg, elapsed_seconds=elapsed)


def score_fusion(
    bm25_rankings: RankingMap,
    neural_rankings: RankingMap,
    alpha: float = 0.5,
    intersect_candidates: bool = True,
    query_ids: list[str] | None = None,
    candidate_pool: PoolMap | None = None,
) -> RRFResult:
    """Fuse BM25 and neural rankings via per-query Min-Max normalized linear combination."""
    cfg = RRFConfig(k=60, alpha=alpha, intersect_candidates=intersect_candidates)
    target_queries = query_ids if query_ids is not None else list(bm25_rankings.keys())
    if not target_queries:
        raise ValidationError("No query IDs provided for score fusion.")

    started = time.perf_counter()
    fused: RankingMap = {}

    for qid in target_queries:
        candidates = _resolve_candidates(
            [bm25_rankings, neural_rankings], qid, candidate_pool, intersect_candidates
        )
        cand_set = set(candidates)
        bm25_norm = _minmax_normalize(bm25_rankings[qid], cand_set)
        neural_norm = _minmax_normalize(neural_rankings[qid], cand_set)

        scored: list[tuple[float, str]] = []
        for cid in candidates:
            s_b = bm25_norm.get(cid, 0.0)
            s_n = neural_norm.get(cid, 0.0)
            score = (alpha * s_b) + ((1.0 - alpha) * s_n)
            scored.append((score, cid))

        scored.sort(key=lambda row: (-row[0], numeric_sort_key(row[1])))
        fused[qid] = [
            RankedItem(candidate_id=cid, rank=idx, score=score)
            for idx, (score, cid) in enumerate(scored, start=1)
        ]

    elapsed = time.perf_counter() - started
    return RRFResult(rankings=fused, config=cfg, elapsed_seconds=elapsed)


def sweep_alpha(
    bm25_rankings: RankingMap,
    neural_rankings: RankingMap,
    alphas: tuple[float, ...] = (0.25, 0.50, 0.75),
    k: int = 60,
    query_ids: list[str] | None = None,
    candidate_pool: PoolMap | None = None,
    method: str = "rrf",
) -> list[RRFResult]:
    """Sweep alpha weights for either 'rrf' or 'score' fusion."""
    if method == "rrf":
        return [
            reciprocal_rank_fusion(
                bm25_rankings=bm25_rankings,
                neural_rankings=neural_rankings,
                config=RRFConfig(k=k, alpha=alpha),
                query_ids=query_ids,
                candidate_pool=candidate_pool,
            )
            for alpha in alphas
        ]
    if method == "score":
        return [
            score_fusion(
                bm25_rankings=bm25_rankings,
                neural_rankings=neural_rankings,
                alpha=alpha,
                query_ids=query_ids,
                candidate_pool=candidate_pool,
            )
            for alpha in alphas
        ]
    raise ValidationError(f"Unsupported fusion method '{method}'. Use 'rrf' or 'score'.")


def build_rrf_metadata(
    *,
    result: RRFResult,
    neural_name: str,
    subset: str,
    mode: str,
    query_ids: list[str],
    bm25_path: Path,
    neural_path: Path,
    split_path: Path,
    manifest_path: Path | None = None,
    fusion_method: str = "rrf",
    system_a_name: str = "BM25",
) -> dict[str, object]:
    """Build experiment metadata.json matching the group evaluation protocol."""
    split_data = json.loads(Path(split_path).read_text(encoding="utf-8-sig"))
    split_canonical = json.dumps(split_data, sort_keys=True, separators=(",", ":")).encode("utf-8")

    is_score = fusion_method == "score"
    meta: dict[str, object] = {
        "method": (
            f"ScoreFusion_MinMax({system_a_name}+{neural_name})"
            if is_score
            else f"RRF({system_a_name}+{neural_name})"
        ),
        "fusion_method": fusion_method,
        "algorithm_source": (
            "Per-query Min-Max Normalized Linear Score Fusion"
            if is_score
            else "Cormack, Clarke, & Buettcher (SIGIR 2009) - Weighted RRF"
        ),
        "k": None if is_score else result.config.k,
        "alpha": result.config.alpha,
        "subset": subset,
        "evaluation_mode": mode,
        "query_ids": query_ids,
        "query_count": len(query_ids),
        "ranking_rows": sum(len(items) for items in result.rankings.values()),
        "elapsed_seconds": round(result.elapsed_seconds, 6),
        "trainable_parameters": 0,
        "hardware": "CPU",
        "tie_break": "candidate_id_numeric_ascending",
        "split_sha256": hashlib.sha256(split_canonical).hexdigest(),
        "bm25_input": str(bm25_path.as_posix()),
        "bm25_sha256": file_sha256(bm25_path),
        "neural_input": str(neural_path.as_posix()),
        "neural_sha256": file_sha256(neural_path),
    }
    if manifest_path is not None and manifest_path.exists():
        meta["manifest_sha256"] = file_sha256(manifest_path)
    return meta
