"""Schema normalization, adapters (JSON/CSV 3-col & 4-col), and validation for LeCaRD rankings."""

from __future__ import annotations

import csv
import hashlib
import json
import math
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
PoolMap = dict[str, list[str]]


def normalize_id(raw_id: object) -> str:
    """Normalize query or candidate identifiers to canonical strings."""
    if raw_id is None:
        raise ValidationError("Identifier cannot be None.")
    text = str(raw_id).strip()
    if not text:
        raise ValidationError("Identifier cannot be empty.")
    try:
        return str(int(text))
    except ValueError:
        return text


def numeric_sort_key(cid: str) -> tuple[int, int | str]:
    """Match group protocol tie-break: candidate_id_numeric_ascending."""
    try:
        return (0, int(cid))
    except ValueError:
        return (1, cid)


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_split_ids(split_path: Path, split: str) -> list[str]:
    """Load ordered query IDs for a split ('train', 'dev', 'test', or 'all')."""
    data = json.loads(Path(split_path).read_text(encoding="utf-8-sig"))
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


def load_candidate_pools(manifest_path: Path, mode: str = "easy") -> PoolMap:
    """Load locked candidate pools from splits/lecard_candidate_pools.json."""
    if mode not in ("easy", "hard"):
        raise ValidationError(f"Unsupported pool mode '{mode}'. Use 'easy' or 'hard'.")
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8-sig"))
    pools = data.get("pools", {})
    if mode not in pools:
        raise ValidationError(f"Manifest {manifest_path} does not contain pools['{mode}'].")
    return {
        normalize_id(qid): [normalize_id(cid) for cid in cids]
        for qid, cids in pools[mode].items()
    }


def load_labels(label_path: Path) -> LabelMap:
    """Load LeCaRD label_top30_dict.json into normalized {qid: {cid: int_label}}."""
    raw = json.loads(Path(label_path).read_text(encoding="utf-8-sig"))
    labels: LabelMap = {}
    for qid, cand_dict in raw.items():
        nqid = normalize_id(qid)
        labels[nqid] = {normalize_id(cid): int(val) for cid, val in cand_dict.items()}
    return labels


def _load_rankings_json(path: Path) -> RankingMap:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict) and "queries" in raw and isinstance(raw["queries"], dict):
        raw = raw["queries"]
    if not isinstance(raw, dict):
        raise ValidationError(f"Expected JSON object mapping query_id -> list/dict in {path}")

    rankings: RankingMap = {}
    for qid, items in raw.items():
        nqid = normalize_id(qid)
        if isinstance(items, dict):
            # Score-dict format: {cid: score}
            scored_entries: list[tuple[str, float]] = []
            for cid, raw_score in items.items():
                score = float(raw_score)
                if not math.isfinite(score):
                    raise ValidationError(f"Non-finite score for {nqid}/{cid} in {path}")
                scored_entries.append((normalize_id(cid), score))
            scored_entries.sort(key=lambda pair: (-pair[1], numeric_sort_key(pair[0])))
            rankings[nqid] = [
                RankedItem(candidate_id=cid, rank=idx, score=score)
                for idx, (cid, score) in enumerate(scored_entries, start=1)
            ]
        elif isinstance(items, list):
            parsed: list[RankedItem] = []
            for idx, entry in enumerate(items, start=1):
                if isinstance(entry, dict):
                    cid = normalize_id(entry.get("candidate_id"))
                    rank = int(entry.get("rank", idx))
                    raw_score = entry.get("score")
                    score = float(raw_score) if raw_score is not None else None
                    if score is not None and not math.isfinite(score):
                        raise ValidationError(f"Non-finite score for {nqid}/{cid} in {path}")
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
        else:
            raise ValidationError(f"Query '{nqid}' must map to a list or dict in {path}")
    return rankings


def _load_rankings_csv(path: Path) -> RankingMap:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        has_rank = {"query_id", "candidate_id", "rank"}.issubset(fieldnames)
        has_score_only = {"query_id", "candidate_id", "score"}.issubset(fieldnames)

        if not has_rank and not has_score_only:
            raise ValidationError(
                f"CSV {path} must contain (query_id, candidate_id, rank) "
                f"or (query_id, candidate_id, score); got {reader.fieldnames}"
            )

        if has_rank:
            grouped: dict[str, list[RankedItem]] = {}
            for row in reader:
                qid = normalize_id(row["query_id"])
                cid = normalize_id(row["candidate_id"])
                rank = int(row["rank"])
                raw_score = row.get("score")
                score = float(raw_score) if raw_score not in (None, "") else None
                if score is not None and not math.isfinite(score):
                    raise ValidationError(f"Non-finite score for {qid}/{cid} in {path}")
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

        # 3-column KELLER score format: (query_id, candidate_id, score)
        grouped_scores: dict[str, list[tuple[str, float]]] = {}
        seen_pairs: set[tuple[str, str]] = set()
        for row in reader:
            qid = normalize_id(row["query_id"])
            cid = normalize_id(row["candidate_id"])
            if (qid, cid) in seen_pairs:
                raise ValidationError(f"Duplicate pair ({qid}, {cid}) in {path}")
            seen_pairs.add((qid, cid))
            score = float(row["score"])
            if not math.isfinite(score):
                raise ValidationError(f"Non-finite score for {qid}/{cid} in {path}")
            grouped_scores.setdefault(qid, []).append((cid, score))

        rankings = {}
        for qid, entries in grouped_scores.items():
            entries.sort(key=lambda pair: (-pair[1], numeric_sort_key(pair[0])))
            rankings[qid] = [
                RankedItem(candidate_id=cid, rank=i, score=score)
                for i, (cid, score) in enumerate(entries, start=1)
            ]
        return rankings


def load_rankings(path: Path) -> RankingMap:
    """Load rankings from LEAD JSON, 4-column BM25 CSV, or 3-column KELLER CSV."""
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
    candidate_pool: PoolMap | None = None,
    require_exact_query_match: bool = True,
    verify_score_order: bool = False,
) -> list[str]:
    """Validate ranking integrity and optionally check alignment against split/manifest."""
    if not rankings:
        raise ValidationError("Rankings cannot be empty.")

    if expected_query_ids is not None:
        expected_list = [normalize_id(qid) for qid in expected_query_ids]
        expected_set = set(expected_list)
        actual_set = set(rankings.keys())
        missing = sorted(expected_set - actual_set)
        extra = sorted(actual_set - expected_set)
        if missing:
            raise ValidationError(
                f"Missing expected query IDs: {missing[:5]} (total {len(missing)})"
            )
        if require_exact_query_match and extra:
            raise ValidationError(
                f"Unexpected extra query IDs: {extra[:5]} (total {len(extra)})"
            )
        target_queries = expected_list
    else:
        target_queries = list(rankings.keys())

    for qid in target_queries:
        items = rankings[qid]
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
        if verify_score_order and all(item.score is not None for item in items):
            expected_order = sorted(
                items,
                key=lambda it: (-float(it.score), numeric_sort_key(it.candidate_id)),  # type: ignore[arg-type]
            )
            if [it.candidate_id for it in items] != [it.candidate_id for it in expected_order]:
                raise ValidationError(
                    f"Rank disagrees with score/numeric tie rule in query '{qid}'."
                )
        if candidate_pool is not None:
            if qid not in candidate_pool:
                raise ValidationError(f"Query '{qid}' missing in candidate pool manifest.")
            expected_pool = set(candidate_pool[qid])
            if seen != expected_pool:
                missing_c = sorted(expected_pool - seen, key=numeric_sort_key)[:5]
                extra_c = sorted(seen - expected_pool, key=numeric_sort_key)[:5]
                raise ValidationError(
                    f"Candidate pool mismatch for query '{qid}': "
                    f"missing={missing_c}, extra={extra_c}"
                )

    return target_queries


def filter_rankings_by_split(rankings: RankingMap, query_ids: Iterable[str]) -> RankingMap:
    """Subset rankings to the given ordered query IDs."""
    ordered = [normalize_id(qid) for qid in query_ids]
    missing = [qid for qid in ordered if qid not in rankings]
    if missing:
        raise ValidationError(f"Cannot subset split; missing queries: {missing[:5]}")
    return {qid: rankings[qid] for qid in ordered}


def save_rankings_csv(rankings: RankingMap, path: Path) -> None:
    """Save rankings in canonical CSV format compatible with scripts/evaluate.py."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["query_id", "candidate_id", "rank", "score"])
        for qid, items in rankings.items():
            for item in items:
                score_val = "" if item.score is None else repr(float(item.score))
                writer.writerow([qid, item.candidate_id, item.rank, score_val])


def save_rankings_json(rankings: RankingMap, path: Path) -> None:
    """Save rankings in LEAD-compatible JSON format ({qid: [cid_1, cid_2, ...]})."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        qid: [item.candidate_id for item in items] for qid, items in rankings.items()
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
