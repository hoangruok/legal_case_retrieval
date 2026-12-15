import argparse
import hashlib
import json
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from scripts.evaluate import read_json
from scripts.lecard import DEFAULT_DATA, DEFAULT_SPLIT, json_hash, load_lecard


def normalize(text):
    return "".join(unicodedata.normalize("NFKC", text).split())


def read_array(path):
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as stream:
        buffer = ""
        started = False
        while True:
            chunk = stream.read(1024 * 1024)
            buffer += chunk
            while True:
                buffer = buffer.lstrip()
                if not started:
                    if not buffer:
                        break
                    if buffer[0] != "[":
                        raise ValueError("Expected a JSON array")
                    buffer, started = buffer[1:], True
                    continue
                if buffer.startswith("]"):
                    if buffer[1:].strip() or stream.read().strip():
                        raise ValueError("Unexpected content after JSON array")
                    return
                if buffer.startswith(","):
                    buffer = buffer[1:].lstrip()
                try:
                    item, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    if not chunk:
                        raise ValueError("Incomplete JSON array")
                    break
                yield item
                buffer = buffer[end:]
            if not chunk:
                raise ValueError("Incomplete JSON array")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    dataset = load_lecard(DEFAULT_DATA)
    split = read_json(DEFAULT_SPLIT)
    target_ids = {"3", "3746", "3862", "6046", "6700", "6909"}
    if not target_ids <= set(split["test"]):
        raise ValueError("Expected query IDs are not in the test split")
    targets = defaultdict(list)
    target_queries = {}
    for qid, text in dataset.queries.items():
        value = normalize(text)
        targets[hashlib.sha256(value.encode("utf-8")).hexdigest()].append(
            {"type": "query", "query_id": qid}
        )
        if qid in target_ids:
            target_queries[qid] = value
    for qid, candidates in dataset.candidates.items():
        for cid, candidate in candidates.items():
            value = normalize(candidate.text)
            targets[hashlib.sha256(value.encode("utf-8")).hexdigest()].append(
                {"type": "candidate", "query_id": qid, "candidate_id": cid}
            )
    exact = []
    contained = []
    fields = Counter()
    row_count = 0
    for row in read_array(args.train):
        if not isinstance(row, dict):
            raise ValueError("Expected training records to be objects")
        row_count += 1
        for field, text in row.items():
            if not isinstance(text, str) or len(text) < 80:
                continue
            value = normalize(text)
            if len(value) < 80:
                continue
            fields[field] += 1
            digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
            for target in targets.get(digest, []):
                exact.append({"train_row": row_count, "train_id": row.get("uniqid"),
                              "train_field": field, **target})
            for qid, query in target_queries.items():
                if len(query) >= 80 and query in value:
                    contained.append({"train_row": row_count, "train_id": row.get("uniqid"),
                                      "train_field": field, "query_id": qid})
    with args.train.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    result = {
        "train_file_sha256": digest,
        "train_rows": row_count,
        "train_string_fields_min_normalized_length": 80,
        "fields_checked": dict(sorted(fields.items())),
        "split_sha256": json_hash(split),
        "lecard_source_sha256": dataset.source_sha256,
        "lecard_queries_checked": len(dataset.queries),
        "lecard_candidate_pairs_checked": sum(map(len, dataset.candidates.values())),
        "normalization": "NFKC and remove whitespace",
        "exact_matches": exact,
        "six_test_query_ids": sorted(target_ids, key=int),
        "six_queries_contained_in_training_fields": contained,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"train_rows": row_count, "exact_matches": len(exact),
                      "six_query_containment_matches": len(contained)}, indent=2))


if __name__ == "__main__":
    main()
