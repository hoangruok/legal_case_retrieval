"""Dựng pool BM25 xấp xỉ cho query LeCaRD toàn positive."""
import argparse
import csv
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from scripts.bm25 import BM25, Tokenizer
from scripts.keller_train_smoke import sha256_file, valid_subfacts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--candidate-dir', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    base = args.repo / 'data/LeCaRD'
    query_path = base / 'query/query_total.json'
    label_path = base / 'label/label_top30_dict.json'
    facts_path = base / 'candidates/doc_fact.json'
    data = json.loads(query_path.read_text(encoding='utf-8-sig'))
    labels = json.loads(label_path.read_text(encoding='utf-8-sig'))
    facts = json.loads(facts_path.read_text(encoding='utf-8-sig'))
    qid = '3342'
    positive_queries = sorted(q for q, row in labels.items() if row and all(v == 3 for v in row.values()))
    if positive_queries != [qid] or len(labels[qid]) != 30:
        raise ValueError(f'Unexpected all-positive query: {positive_queries}')
    text = data[qid]['q']
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Query text missing')
    archives = [args.candidate_dir / 'candidates1.zip', args.candidate_dir / 'candidates2.zip']
    documents = {}
    content_digests = {}
    pairs = set()
    for archive in archives:
        with ZipFile(archive) as z:
            for name in z.namelist():
                member = PurePosixPath(name.replace('\\', '/'))
                if member.suffix != '.json' or '__MACOSX' in member.parts:
                    continue
                did, item_qid = member.stem, member.parent.name
                if str(int(did)) != did or item_qid not in data or (item_qid, did) in pairs:
                    raise ValueError(f'Invalid candidate member: {name}')
                pairs.add((item_qid, did))
                value = json.loads(z.read(name))['ajjbqk']
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f'Empty candidate: {name}')
                digest = hashlib.sha256(''.join(value.split()).encode('utf8')).hexdigest()
                if did in content_digests and content_digests[did] != digest:
                    raise ValueError(f'Conflicting candidate text: {did}')
                documents.setdefault(did, value)
                content_digests[did] = digest
    if len(documents) != 9088 or len(pairs) != 10718:
        raise ValueError(f'Unexpected corpus size: {len(documents)} / {len(pairs)}')
    if any((qid, did) not in pairs for did in labels[qid]):
        raise ValueError('Missing labeled candidate')
    started = time.perf_counter()
    tokenizer = Tokenizer('jieba')
    query = Counter(tokenizer(text))
    tokenized = {did: Counter(tokenizer(doc)) for did, doc in documents.items()}
    model = BM25(BM25.fit(tokenized.values()), k1=1.2, b=0.75)
    ranking = sorted(((model.score(query, terms), did) for did, terms in tokenized.items()),
                     key=lambda item: (-item[0], int(item[1])))
    window = [{'query_id': qid, 'candidate_id': did, 'bm25_rank': rank, 'bm25_score': score,
               'already_judged': did in labels[qid], 'has_valid_subfacts': bool(valid_subfacts(facts.get(did)))}
              for rank, (score, did) in enumerate(ranking, 1) if 100 <= rank <= 150]
    eligible = [row for row in window if not row['already_judged']]
    cached = [row for row in eligible if row['has_valid_subfacts']]
    if len(eligible) < 10:
        raise ValueError('Fewer than 10 unjudged documents')
    seed = int.from_bytes(hashlib.sha256(f'{args.seed}:{qid}'.encode('ascii')).digest(), 'big')
    def sample(rows):
        return sorted(random.Random(seed).sample(rows, 10), key=lambda row: row['bm25_rank'])
    unconditioned = sample(eligible)
    conditioned = sample(cached) if len(cached) >= 10 else []
    args.output.mkdir(parents=True)
    for name, rows in [('bm25_window.csv', window), ('sample_unconditioned.csv', unconditioned),
                       ('sample_cached.csv', conditioned)]:
        with (args.output / name).open('x', encoding='utf8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(window[0]))
            writer.writeheader()
            writer.writerows(rows)
    info = {'query_id': qid, 'corpus_documents': len(documents), 'candidate_pairs': len(pairs),
            'existing_labeled_candidates': len(labels[qid]), 'bm25_window': [100, 150],
            'unjudged_in_window': len(eligible), 'unjudged_with_valid_subfacts': len(cached),
            'unconditioned_missing_subfacts': sum(not r['has_valid_subfacts'] for r in unconditioned),
            'cached_sample_count': len(conditioned), 'seed': args.seed,
            'bm25': {'k1': 1.2, 'b': 0.75, 'implementation': 'group okapi_log1p_idf',
                     'query_field': 'q', 'candidate_field': 'ajjbqk',
                     'tokenizer': tokenizer.spec, 'average_length': model.average_length},
            'inputs_sha256': {'queries': sha256_file(query_path), 'labels': sha256_file(label_path),
                              'doc_subfacts': sha256_file(facts_path),
                              **{p.name: sha256_file(p) for p in archives}},
            'outputs_sha256': {name: sha256_file(args.output / name) for name in
                               ('bm25_window.csv', 'sample_unconditioned.csv', 'sample_cached.csv')},
            'seconds': round(time.perf_counter() - started, 2),
            'notes': ['BM25 and random selection reconstructed; author ranking not available.',
                      'Cached sample is conditioned on valid author subfacts.',
                      'Unjudged candidates are not verified negative labels.']}
    (args.output / 'metadata.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    print(json.dumps(info, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
