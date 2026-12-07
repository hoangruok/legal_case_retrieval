"""Kiểm tra candidate trong CSV có khớp CaseEncoder dev16 không.

Script chỉ kiểm tra các query được chọn, không tính NDCG.
Thứ hạng của hai model không cần giống nhau.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


DEFAULT_QUERIES = ("5156", "4873", "4829", "5187", "-3859")
DEFAULT_REFERENCE = (
    Path(__file__).resolve().parents[1]
    / "result"
    / "caseencoder"
    / "dev16"
    / "rerun_2711"
    / "ranking.csv"
)


def read_csv(path: Path) -> tuple[list[dict[str, str]], set[str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or [])
        if not {"query_id", "candidate_id"}.issubset(fields):
            raise ValueError(f"{path}: cần các cột query_id và candidate_id")
        return list(reader), fields


def group_selected(rows: list[dict[str, str]], queries: set[str]):
    groups = defaultdict(list)
    for row in rows:
        qid = (row.get("query_id") or "").strip()
        if qid in queries:
            cid = (row.get("candidate_id") or "").strip()
            groups[qid].append({**row, "query_id": qid, "candidate_id": cid})
    return groups


def format_examples(values: set[str], limit: int = 8) -> str:
    def sort_key(value: str):
        try:
            return (0, int(value), value)
        except ValueError:
            return (1, 0, value)

    examples = sorted(values, key=sort_key)[:limit]
    return ", ".join(examples) or "(không)"


def check_query(qid: str, reference: list[dict], candidate: list[dict], fields: set[str]) -> bool:
    ref_ids = [row["candidate_id"] for row in reference]
    ids = [row["candidate_id"] for row in candidate]
    duplicates = {cid for cid, count in Counter(ids).items() if count > 1}
    missing = set(ref_ids) - set(ids)
    extra = set(ids) - set(ref_ids)
    errors = []
    if not reference or len(set(ref_ids)) != len(ref_ids):
        errors.append("ranking tham chiếu thiếu query hoặc có candidate trùng")
    if duplicates:
        errors.append(f"candidate trùng ({len(duplicates)}): {format_examples(duplicates)}")
    if missing:
        errors.append(f"candidate thiếu ({len(missing)}): {format_examples(missing)}")
    if extra:
        errors.append(f"candidate thừa ({len(extra)}): {format_examples(extra)}")

    ranks = None
    if "rank" in fields:
        try:
            ranks = [int(row.get("rank") or "") for row in candidate]
            if sorted(ranks) != list(range(1, len(candidate) + 1)):
                errors.append("rank phải liên tiếp từ 1 và không trùng")
        except ValueError:
            errors.append("rank phải là số nguyên")

    scores = None
    if "score" in fields:
        try:
            scores = [float(row.get("score") or "") for row in candidate]
            if not all(math.isfinite(score) for score in scores):
                errors.append("score phải hữu hạn")
                scores = None
        except ValueError:
            errors.append("score phải là số")

    if ranks is not None and scores is not None and len(set(ranks)) == len(ranks):
        try:
            actual = [ids[index] for index in sorted(range(len(ids)), key=lambda index: ranks[index])]
            expected = [
                ids[index]
                for index in sorted(range(len(ids)), key=lambda index: (-scores[index], int(ids[index])))
            ]
            if actual != expected:
                errors.append("rank không theo score giảm dần và ID số tăng khi hòa")
        except ValueError:
            errors.append("candidate_id phải là số để kiểm tra quy tắc hòa")

    state = "ĐẠT" if not errors else "CẦN KIỂM TRA"
    print(f"Query {qid}: {state} — tham chiếu {len(ref_ids)}, file kiểm tra {len(ids)}")
    for error in errors:
        print(f"  - {error}")
    return not errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_csv", type=Path, help="CSV cần đối chiếu")
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE, help="CSV CaseEncoder tham chiếu")
    parser.add_argument("--query-ids", nargs="+", default=list(DEFAULT_QUERIES), help="Các query dev cần kiểm tra")
    args = parser.parse_args()
    if len(set(args.query_ids)) != len(args.query_ids):
        parser.error("Danh sách query ID không được trùng")

    reference_rows, _ = read_csv(args.reference)
    candidate_rows, fields = read_csv(args.candidate_csv)
    queries = set(args.query_ids)
    references = group_selected(reference_rows, queries)
    candidates = group_selected(candidate_rows, queries)
    print("Kiểm tra riêng các query:", ", ".join(args.query_ids))
    if "rank" not in fields or "score" not in fields:
        print("Lưu ý: chưa đủ cả rank và score để kiểm tra quy tắc xếp hạng.")
    checks = [check_query(qid, references[qid], candidates[qid], fields) for qid in args.query_ids]
    print("Kết quả:", "ĐẠT tất cả query đã chọn" if all(checks) else "có query cần kiểm tra")
    return 0 if all(checks) else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    try:
        raise SystemExit(main())
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        print(f"Lỗi: {exc}", file=sys.stderr)
        raise SystemExit(2)
