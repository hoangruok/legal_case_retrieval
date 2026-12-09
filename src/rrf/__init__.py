"""Core package for Reciprocal Rank Fusion (RRF) and unified LeCaRD evaluation."""

from .fusion import RRFConfig, RRFResult, reciprocal_rank_fusion, sweep_alpha
from .metrics import EvaluationSummary, evaluate_rankings
from .schema import (
    RankedItem,
    RankingMap,
    ValidationError,
    load_labels,
    load_rankings,
    load_split_ids,
    save_rankings_csv,
    save_rankings_json,
    validate_rankings,
)

__all__ = [
    "EvaluationSummary",
    "RankedItem",
    "RankingMap",
    "RRFConfig",
    "RRFResult",
    "ValidationError",
    "evaluate_rankings",
    "load_labels",
    "load_rankings",
    "load_split_ids",
    "reciprocal_rank_fusion",
    "save_rankings_csv",
    "save_rankings_json",
    "sweep_alpha",
    "validate_rankings",
]
