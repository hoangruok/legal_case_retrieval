"""Lấy mẫu xấp xỉ trong khoảng BM25 có sẵn cache sub-facts."""
import argparse
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from scripts.keller_train_smoke import sha256_file, valid_subfacts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', required=True, type=Path)
    p.add_argument('--pool', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    metadata = json.loads((args.pool / 'metadata.json').read_text(encoding='utf8'))
    window = args.pool / 'bm25_window.csv'
    if sha256_file(window) != metadata['window_sha256']:
        raise ValueError('BM25 window hash mismatch')
    base = args.repo / 'data/LeCaRDv2'
    facts_path = base / 'candidates/doc_fact.json'
    labels_path = base / 'label/relevence.trec'
    for name, path in [('doc_subfacts', facts_path), ('labels', labels_path)]:
        if sha256_file(path) != metadata['inputs_sha256'][name]:
            raise ValueError(f'Input hash mismatch: {name}')
    facts = json.loads(facts_path.read_text(encoding='utf-8-sig'))
    judged = defaultdict(set)
    for line in labels_path.read_text(encoding='utf-8-sig').splitlines():
        q, _, did, _ = line.split()
        judged[q].add(did)
    with window.open(encoding='utf8', newline='') as f:
        rows = list(csv.DictReader(f))
    eligible = defaultdict(list)
    for row in rows:
        if row['candidate_id'] not in judged[row['query_id']] and valid_subfacts(facts.get(row['candidate_id'])):
            eligible[row['query_id']].append(row)
    qids = metadata['test_queries']
    selected = []
    for q in qids:
        if len(eligible[q]) < 10:
            raise ValueError(f'Insufficient cached candidates for query {q}')
        seed = int.from_bytes(hashlib.sha256(f"{metadata['selection']['seed']}:{q}".encode('ascii')).digest(), 'big')
        selected.extend(sorted(random.Random(seed).sample(eligible[q], 10), key=lambda x: int(x['bm25_rank'])))
    if len(selected) != 470 or len({(r['query_id'], r['candidate_id']) for r in selected}) != 470:
        raise ValueError('Invalid sample')
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / 'candidates.csv'
    with path.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id', 'candidate_id', 'bm25_rank', 'bm25_score'])
        writer.writeheader()
        writer.writerows(selected)
    result = {'query_count': len(qids), 'candidate_pairs': len(selected),
              'minimum_eligible_per_query': min(map(len, eligible.values())),
              'maximum_eligible_per_query': max(map(len, eligible.values())),
              'source_metadata_sha256': sha256_file(args.pool / 'metadata.json'),
              'source_window_sha256': sha256_file(window), 'candidates_sha256': sha256_file(path),
              'seed': metadata['selection']['seed'],
              'sampling': '10 unjudged candidates per query, uniformly sampled from ranks 100–150 with valid author subfacts',
              'caveats': ['BM25 and exact sample reconstructed', 'sample conditioned on available subfacts',
                          'unjudged documents assumed relevance 0 for evaluation, not human-labeled negatives']}
    (args.output / 'metadata.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
