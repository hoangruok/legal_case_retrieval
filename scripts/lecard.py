import argparse
import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from scripts.evaluate import read_json, validate_split


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data/LeCaRD"
DEFAULT_SPLIT = ROOT / "splits/lecard_split_seed42.json"


def text_hash(text: str) -> str:
    return hashlib.sha256("".join(text.split()).encode("utf-8")).hexdigest()


def json_hash(value) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def numeric_id(value) -> str:
    result = str(value)
    if str(int(result)) != result:
        raise ValueError(f"Invalid numeric ID: {value}")
    return result


@dataclass(frozen=True)
class Candidate:
    identity: str
    text: str


@dataclass
class LeCaRD:
    queries: dict[str, str]
    labels: dict[str, dict[str, int]]
    candidates: dict[str, dict[str, Candidate]]
    source_sha256: dict[str, str]

    def corpus(self, query_ids):
        documents = {}
        hashes = {}
        for qid in query_ids:
            for candidate in self.candidates[qid].values():
                digest = text_hash(candidate.text)
                if (
                    candidate.identity in hashes
                    and hashes[candidate.identity] != digest
                ):
                    raise ValueError(f"Conflicting text for {candidate.identity}")
                documents.setdefault(candidate.identity, candidate.text)
                hashes[candidate.identity] = digest
        return documents

    def pool(self, query_ids, mode: str):
        source = self.labels if mode == "easy" else self.candidates
        return {qid: sorted(source[qid], key=int) for qid in query_ids}

    def manifest(self, split):
        query_ids = [
            qid for part in ("train", "dev", "test") for qid in split[part]
        ]
        if set(query_ids) != set(self.queries):
            raise ValueError("Split and raw query IDs differ")
        corpus = self.corpus(sorted(self.queries, key=int))
        hashes = defaultdict(list)
        for identity, text in corpus.items():
            hashes[text_hash(text)].append(identity)
        return {
            "schema_version": 1,
            "split_sha256": json_hash(split),
            "query_ids": split,
            "query_field": "q",
            "candidate_field": "ajjbqk",
            "source_sha256": self.source_sha256,
            "query_count": len(self.queries),
            "candidate_pairs": sum(map(len, self.candidates.values())),
            "unique_documents": len(corpus),
            "pools": {
                mode: self.pool(query_ids, mode) for mode in ("easy", "hard")
            },
            "query_text_sha256": {
                qid: text_hash(self.queries[qid]) for qid in query_ids
            },
            "label_query_sha256": {
                qid: json_hash(self.labels[qid]) for qid in query_ids
            },
            "document_text_sha256": {
                identity: text_hash(text) for identity, text in corpus.items()
            },
            "identical_text_groups": [
                identities for identities in hashes.values() if len(identities) > 1
            ],
        }


def candidate_records(directory: Path, query_ids: set[str]):
    archives = sorted(directory.glob("*.zip"))
    if archives:
        for path in archives:
            with ZipFile(path) as archive:
                for name in sorted(archive.namelist()):
                    member = PurePosixPath(name.replace("\\", "/"))
                    if (
                        member.suffix != ".json"
                        or "__MACOSX" in member.parts
                        or member.parent.name not in query_ids
                    ):
                        continue
                    yield (
                        member.parent.name, member.stem, json.loads(archive.read(name))
                    )
    else:
        for path in sorted(directory.rglob("*.json")):
            if path.parent.name in query_ids:
                yield path.parent.name, path.stem, read_json(path)


def load_lecard(directory: Path) -> LeCaRD:
    query_path = directory / "query/query.json"
    label_path = directory / "label/label_top30_dict.json"
    with query_path.open(encoding="utf-8-sig") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    queries = {}
    for row in rows:
        qid = numeric_id(row["ridx"])
        if qid in queries:
            raise ValueError(f"Duplicate query: {qid}")
        if not isinstance(row.get("q"), str) or not row["q"].strip():
            raise ValueError(f"Missing query text: {qid}")
        queries[qid] = row["q"]
    raw_labels = read_json(label_path)
    labels = {}
    for qid in queries:
        labels[qid] = {
            numeric_id(cid): gain for cid, gain in raw_labels[qid].items()
        }
        if not labels[qid] or any(
            type(gain) is not int or gain not in (0, 1, 2, 3)
            for gain in labels[qid].values()
        ):
            raise ValueError(f"Invalid labels: {qid}")
    candidates = {qid: {} for qid in queries}
    for qid, candidate_id, record in candidate_records(
        directory / "candidates", set(queries)
    ):
        cid = numeric_id(candidate_id)
        if cid in candidates[qid]:
            raise ValueError(f"Duplicate candidate file: {qid}/{cid}")
        text = record.get("ajjbqk")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Missing ajjbqk: {qid}/{cid}")
        identity = next(
            (f"{field}:{record[field]}" for field in ("writId", "ajId")
             if record.get(field)),
            f"candidate_id:{cid}",
        )
        candidates[qid][cid] = Candidate(identity, text)
    for qid in queries:
        missing = set(labels[qid]) - set(candidates[qid])
        if missing:
            examples = sorted(missing, key=int)[:5]
            raise ValueError(f"Missing labeled candidate files: {qid}: {examples}")
    candidate_digest = {
        qid: {cid: [row.identity, text_hash(row.text)] for cid, row in items.items()}
        for qid, items in candidates.items()
    }
    sources = {
        "queries": hashlib.sha256(query_path.read_bytes()).hexdigest(),
        "labels": hashlib.sha256(label_path.read_bytes()).hexdigest(),
        "candidate_content": json_hash(candidate_digest),
    }
    return LeCaRD(queries, labels, candidates, sources)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate raw LeCaRD and export pools."
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    try:
        split = read_json(args.split)
        validate_split(split, "dev")
        manifest = load_lecard(args.data_dir).manifest(split)
        audit = {
            key: manifest.pop(key) for key in (
                "query_text_sha256", "document_text_sha256", "identical_text_groups"
            )
        }
        if args.audit_output:
            args.audit_output.parent.mkdir(parents=True, exist_ok=True)
            with args.audit_output.open("x", encoding="utf-8") as stream:
                json.dump(audit, stream, ensure_ascii=False, indent=2)
                stream.write("\n")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(manifest, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        print(json.dumps({
            key: manifest[key] for key in (
                "query_count", "candidate_pairs", "unique_documents", "split_sha256"
            )
        }, indent=2))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Data preparation failed: {error}\n")


if __name__ == "__main__":
    main()
