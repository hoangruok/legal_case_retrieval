"""Schema normalization, adapters (JSON/CSV), and validation for LeCaRD rankings."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


class ValidationError(ValueError):
    """Raised when ranking or label data violates the group data contract."""


@dataclass(frozen=True)
class RankedItem:
    """Single ranked candidate for a query."""

    candidate_id: str
    rank: int
    score: float | None = None


RankingMap = dict[str, list[RankedItem]]
LabelMap = dict[str, dict[str, int]]


def normalize_id(raw_id: object) -> str:
    """Normalize query or candidate identifiers to canonical strings."""
    if raw_id is None:
        raise ValidationError("Identifier cannot be None.")
    text = str(raw_id).strip()
    if not text:
        raise ValidationError("Identifier cannot be empty.")
    return text


def load_split_ids(split_path: Path, split: str) -> list[str]:
    """Load ordered query IDs for a split ('train', 'dev', 'test', or 'all')."""
    data = json.loads(Path(split_path).read_text(encoding="utf-8"))
    if split == "all":
        ordered: list[str] = []
        for part in ("train", "dev", "test"):
            ordered.extend(normalize_id(qid) for qid in data.get(part, []))
        return ordered
    if split not in data:
        raise ValidationError(
            f"Unknown split '{split}'. Available splits: {sorted(data.keys())}"
        )
    return [normalize_id(qid) for qid in data[split]]


def load_labels(label_path: Path) -> LabelMap:
    """Load LeCaRD label_top30_dict.json into normalized {qid: {cid: int_label}}."""
    raw = json.loads(Path(label_path).read_text(encoding="utf-8"))
    labels: LabelMap = {}
    for qid, cand_dict in raw.items():
        nqid = normalize_id(qid)
        labels[nqid] = {normalize_id(cid): int(val) for cid, val in cand_dict.items()}
    return labels


def _load_rankings_json(path: Path) -> RankingMap:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "queries" in raw and isinstance(raw["queries"], dict):
        raw = raw["queries"]
    if not isinstance(raw, dict):
        raise ValidationError(f"Expected JSON object mapping query_id -> list in {path}")

    rankings: RankingMap = {}
    for qid, items in raw.items():
        nqid = normalize_id(qid)
        if not isinstance(items, list):
            raise ValidationError(f"Query '{nqid}' must map to a list in {path}")
        parsed: list[RankedItem] = []
        for idx, entry in enumerate(items, start=1):
            if isinstance(entry, dict):
                cid = normalize_id(entry.get("candidate_id"))
                rank = int(entry.get("rank", idx))
                score = (
                    float(entry["score"]) if entry.get("score") is not None else None
                )
            else:
                cid = normalize_id(entry)
                rank = idx
                score = None
            parsed.append(RankedItem(candidate_id=cid, rank=rank, score=score))
        parsed.sort(key=lambda x: x.rank)
        rankings[nqid] = [
            RankedItem(candidate_id=item.candidate_id, rank=i, score=item.score)
            for i, item in enumerate(parsed, start=1)
        ]
    return rankings


def _load_rankings_csv(path: Path) -> RankingMap:
    grouped: dict[str, list[RankedItem]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"query_id", "candidate_id", "rank"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValidationError(
                f"CSV {path} must contain columns {sorted(required)}; got {reader.fieldnames}"
            )
        for row in reader:
            qid = normalize_id(row["query_id"])
            cid = normalize_id(row["candidate_id"])
            rank = int(row["rank"])
            raw_score = row.get("score")
            score = float(raw_score) if raw_score not in (None, "") else None
            grouped.setdefault(qid, []).append(
                RankedItem(candidate_id=cid, rank=rank, score=score)
            )

    rankings: RankingMap = {}
    for qid, items in grouped.items():
        items.sort(key=lambda x: x.rank)
        rankings[qid] = [
            RankedItem(candidate_id=item.candidate_id, rank=i, score=item.score)
            for i, item in enumerate(items, start=1)
        ]
    return rankings


def load_rankings(path: Path) -> RankingMap:
    """Load rankings from either LEAD-style JSON or CaseEncoder-style CSV."""
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        return _load_rankings_json(file_path)
    if suffix == ".csv":
        return _load_rankings_csv(file_path)
    raise ValidationError(f"Unsupported ranking file format '{suffix}' for {file_path}")


def validate_rankings(
    rankings: RankingMap,
    expected_query_ids: Iterable[str] | None = None,
    min_candidates: int = 1,
    exact_candidates: int | None = None,
    require_exact_query_match: bool = True,
) -> list[str]:
    """Validate ranking integrity and optionally check alignment against a split.

    Returns the validated ordered list of query IDs.
    """
    if not rankings:
        raise ValidationError("Rankings cannot be empty.")

    for qid, items in rankings.items():
        if len(items) < min_candidates:
            raise ValidationError(
                f"Query '{qid}' has {len(items)} candidates, expected >= {min_candidates}."
            )
        if exact_candidates is not None and len(items) != exact_candidates:
            raise ValidationError(
                f"Query '{qid}' has {len(items)} candidates, expected {exact_candidates}."
            )
        seen: set[str] = set()
        for expected_rank, item in enumerate(items, start=1):
            if item.candidate_id in seen:
                raise ValidationError(
                    f"Duplicate candidate_id '{item.candidate_id}' in query '{qid}'."
                )
            seen.add(item.candidate_id)
            if item.rank != expected_rank:
                raise ValidationError(
                    f"Non-contiguous rank {item.rank} (expected {expected_rank}) in query '{qid}'."
                )

    if expected_query_ids is None:
        return list(rankings.keys())

    expected_list = [normalize_id(qid) for qid in expected_query_ids]
    expected_set = set(expected_list)
    actual_set = set(rankings.keys())
    missing = sorted(expected_set - actual_set)
    extra = sorted(actual_set - expected_set)

    if missing:
        raise ValidationError(f"Missing expected query IDs: {missing[:5]} (total {len(missing)})")
    if require_exact_query_match and extra:
        raise ValidationError(f"Unexpected extra query IDs: {extra[:5]} (total {len(extra)})")
    return expected_list


def filter_rankings_by_split(rankings: RankingMap, query_ids: Iterable[str]) -> RankingMap:
    """Subset rankings to the given ordered query IDs."""
    ordered = [normalize_id(qid) for qid in query_ids]
    missing = [qid for qid in ordered if qid not in rankings]
    if missing:
        raise ValidationError(f"Cannot subset split; missing queries: {missing[:5]}")
    return {qid: rankings[qid] for qid in ordered}


def save_rankings_csv(rankings: RankingMap, path: Path) -> None:
    """Save rankings in canonical CSV format (query_id,candidate_id,rank,score)."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", "candidate_id", "rank", "score"])
        for qid, items in rankings.items():
            for item in items:
                score_val = "" if item.score is None else f"{item.score:.8f}"
                writer.writerow([qid, item.candidate_id, item.rank, score_val])


def save_rankings_json(rankings: RankingMap, path: Path) -> None:
    """Save rankings in LEAD-compatible JSON format ({qid: [cid_1, cid_2, ...]})."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        qid: [item.candidate_id for item in items] for qid, items in rankings.items()
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
