"""Kiểm tra trùng chính xác giữa query train LeCaRDv2 và LeCaRD dev/test."""
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def text_hash(value):
    if not isinstance(value, str):
        return None
    normalized = ''.join(unicodedata.normalize('NFKC', value).split())
    return hashlib.sha256(normalized.encode('utf-8')).hexdigest() if normalized else None


def check_overlap(source, lecard_data, split_path):
    split = json.loads(split_path.read_text(encoding='utf-8'))
    eval_ids = {part: set(map(str, split[part])) for part in ('dev', 'test')}
    if eval_ids['dev'] & eval_ids['test']:
        raise ValueError('Dev/test query IDs overlap')
    train_hashes = set()
    train_lines = 0
    counts_missing = 0
    for line in (source / 'data/LeCaRDv2/query/train_query.jsonl').read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            train_lines += 1
            h = text_hash(json.loads(line).get('fact'))
            if h:
                train_hashes.add(h)
            else:
                counts_missing += 1
    if not train_hashes:
        raise ValueError('No training query text found')
    counts = Counter()
    seen_queries = set()
    with (lecard_data / 'query/query.json').open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row['ridx'])
            for part, ids in eval_ids.items():
                if qid in ids:
                    if qid in seen_queries:
                        raise ValueError(f'Duplicate query {qid}')
                    seen_queries.add(qid)
                    h = text_hash(row.get('q'))
                    if h is None:
                        raise ValueError(f'Missing query text {qid}')
                    counts[f'{part}_queries_checked'] += 1
                    counts[f'{part}_query_matches'] += int(h in train_hashes)
    if seen_queries != eval_ids['dev'] | eval_ids['test']:
        raise ValueError('Missing evaluation queries')
    zips = sorted((lecard_data / 'candidates').glob('*.zip'))
    if not zips:
        raise FileNotFoundError('No candidate ZIP files')
    pairs = set()
    for path in zips:
        with ZipFile(path) as archive:
            for info in archive.infolist():
                member = PurePosixPath(info.filename)
                if info.is_dir() or member.suffix != '.json':
                    continue
                qid = member.parent.name
                part = next((name for name, ids in eval_ids.items() if qid in ids), None)
                if part is None:
                    continue
                pair = (qid, member.stem)
                if pair in pairs:
                    raise ValueError('Duplicate candidate pair')
                pairs.add(pair)
                record = json.loads(archive.read(info))
                h = text_hash(record.get('ajjbqk'))
                if h is None:
                    raise ValueError(f'Missing candidate text: {qid}/{member.stem}')
                counts[f'{part}_candidate_pairs_checked'] += 1
                counts[f'{part}_candidate_pair_matches'] += int(h in train_hashes)
    if {qid for qid, _ in pairs} != eval_ids['dev'] | eval_ids['test']:
        raise ValueError('Some evaluation queries have no candidate files')
    return {
        'train_query_lines': train_lines,
        'train_queries_without_text': counts_missing,
        'train_query_unique_texts': len(train_hashes),
        **dict(counts),
        'scope': 'NFKC and whitespace removal; exact text only. LeCaRDv2 train query facts vs LeCaRD query and candidate facts.',
        'not_checked': 'LeCaRDv2 training candidate originals, near duplicates, prior SAILER training, and relevance-label overlap.',
    }
