"""Dựng pool BM25 bổ sung cho LeCaRDv2; kiểm tra cache sub-facts."""
import argparse
import collections
import csv
import hashlib
import heapq
import importlib.metadata
import json
import logging
import math
import random
import tarfile
import time
import unicodedata
from pathlib import Path

from scripts.bm25 import BM25
from scripts.keller_train_smoke import sha256_file, valid_subfacts


def ranked_sample(ranking, judged, seed, qid):
    # Positions 100–150 are one-based and inclusive. No cache-based replacement.
    eligible = [row for row in ranking[99:150] if row['candidate_id'] not in judged]
    if len(eligible) < 10:
        raise ValueError(f'Fewer than 10 unjudged candidates in window: {qid}')
    digest = hashlib.sha256(f'{seed}:{qid}'.encode('ascii')).digest()
    selected = random.Random(int.from_bytes(digest, 'big')).sample(eligible, 10)
    return sorted(selected, key=lambda row: row['bm25_rank'])


def main():
    import jieba
    import numpy as np
    import scipy
    from scipy.sparse import csr_matrix
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--candidate-tar', type=Path, required=True)
    p.add_argument('--test-metadata', type=Path, required=True)
    p.add_argument('--test-scores', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cache-dir', type=Path, default=Path('.local_archive'))
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    base = args.repo / 'data/LeCaRDv2'
    paths = {'test_query': base / 'query/test_query.jsonl', 'labels': base / 'label/relevence.trec',
             'query_subfacts': base / 'query/query_fact.json', 'doc_subfacts': base / 'candidates/doc_fact.json'}
    metadata = json.loads(args.test_metadata.read_text(encoding='utf-8-sig'))
    if any(sha256_file(path) != metadata['data_sha256'][name] for name, path in paths.items()):
        raise ValueError('Dataset differs from Test160 evaluation')
    if sha256_file(args.test_scores) != metadata['scores_sha256']:
        raise ValueError('Existing Test160 scores differ')
    with paths['test_query'].open(encoding='utf-8-sig') as f:
        query_records = {str(row['id']): row for line in f if line.strip() for row in [json.loads(line)]}
    if set(query_records) != set(metadata['test_query_ids']) or len(query_records) != 160:
        raise ValueError('Test query IDs differ')
    labels = {q: {} for q in query_records}
    with paths['labels'].open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                q, _, did, rel = line.split()
                if q in labels:
                    if did in labels[q]:
                        raise ValueError(f'Duplicate label: {q}/{did}')
                    labels[q][did] = int(rel)
    qids = sorted((q for q in labels if labels[q] and all(v >= 2 for v in labels[q].values())), key=int)
    if len(qids) != 47:
        raise ValueError(f'Unexpected query count: {len(qids)}')
    jieba.setLogLevel(logging.ERROR)
    tokenizer = jieba.Tokenizer()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.tmp_dir = str(args.cache_dir.resolve())
    tokenizer.initialize()
    def tokens(text):
        text = unicodedata.normalize('NFKC', text).lower()
        return [t for t in tokenizer.cut(text, HMM=False) if any(c.isalnum() for c in t)]
    qterms = [collections.Counter(tokens(query_records[q]['fact'])) for q in qids]
    vocab = sorted({term for terms in qterms for term in terms})
    term_id = {term: i for i, term in enumerate(vocab)}
    if any(not terms for terms in qterms):
        raise ValueError('Empty query')
    started = time.perf_counter()
    doc_frequency = collections.Counter()
    docs, total_length = 0, 0
    doc_ids = set()
    with tarfile.open(args.candidate_tar, 'r:*') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('.json'):
                continue
            did = Path(member.name).stem
            if str(int(did)) != did or did in doc_ids:
                raise ValueError(f'Invalid or duplicate candidate ID: {did}')
            doc_ids.add(did)
            record = json.load(archive.extractfile(member))
            if str(record['pid']) != did or not isinstance(record['fact'], str):
                raise ValueError(f'Invalid candidate: {did}')
            terms = collections.Counter(tokens(record['fact']))
            length = sum(terms.values())
            if not length:
                raise ValueError(f'Empty candidate: {did}')
            doc_frequency.update(term for term in terms if term in term_id)
            docs += 1
            total_length += length
            if docs % 10000 == 0:
                print(f'Index: {docs}', flush=True)
    if docs != 55192:
        raise ValueError(f'Expected 55192 candidate documents, got {docs}')
    avg_length = total_length / docs
    idf = {term: math.log1p((docs - doc_frequency[term] + 0.5) / (doc_frequency[term] + 0.5))
           for term in vocab}
    qi, ti, weights = [], [], []
    for i, terms in enumerate(qterms):
        for term, freq in terms.items():
            qi.append(i); ti.append(term_id[term]); weights.append(freq * idf[term])
    query_matrix = csr_matrix((weights, (qi, ti)), shape=(len(qids), len(vocab)), dtype=np.float64)
    top = [[] for _ in qids]
    rows, cols, vals, batch_ids = [], [], [], []
    def flush():
        if not batch_ids:
            return
        matrix = csr_matrix((vals, (rows, cols)), shape=(len(batch_ids), len(vocab)), dtype=np.float64)
        scores = (matrix @ query_matrix.T).toarray()
        for idx, did in enumerate(batch_ids):
            for j in range(len(qids)):
                item = (float(scores[idx, j]), -int(did))
                if len(top[j]) < 150:
                    heapq.heappush(top[j], item)
                elif item > top[j][0]:
                    heapq.heapreplace(top[j], item)
        rows.clear(); cols.clear(); vals.clear(); batch_ids.clear()
    seen = set()
    with tarfile.open(args.candidate_tar, 'r:*') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('.json'):
                continue
            did = Path(member.name).stem
            if did in seen:
                raise ValueError(f'Duplicate candidate: {did}')
            seen.add(did)
            record = json.load(archive.extractfile(member))
            terms = collections.Counter(tokens(record['fact']))
            length = sum(terms.values())
            norm = 1.2 * (1 - 0.75 + 0.75 * length / avg_length)
            index = len(batch_ids)
            batch_ids.append(did)
            for term, freq in terms.items():
                if term in term_id:
                    rows.append(index); cols.append(term_id[term]); vals.append(freq * 2.2 / (freq + norm))
            if len(batch_ids) == 256:
                flush()
            if len(seen) % 10000 == 0:
                print(f'Rank: {len(seen)}', flush=True)
        flush()
    if seen != doc_ids:
        raise ValueError('Candidate IDs differ between index and ranking passes')
    raw_facts = json.loads(paths['doc_subfacts'].read_text(encoding='utf-8-sig'))
    chosen, windows = [], []
    for qid, heap in zip(qids, top):
        ranked = [{'query_id': qid, 'candidate_id': str(-did), 'bm25_rank': i, 'bm25_score': score}
                  for i, (score, did) in enumerate(sorted(heap, reverse=True), 1)]
        selected = ranked_sample(ranked, labels[qid], args.seed, qid)
        windows.extend(ranked[99:150])
        for selected_row in selected:
            row = dict(selected_row)
            row['has_valid_subfacts'] = bool(valid_subfacts(raw_facts.get(row['candidate_id'])))
            chosen.append(row)
    # Recompute a few selected scores with the group's independent scalar BM25.
    check_rows = [row for qid in (qids[0], qids[-1])
                  for row in [item for item in chosen if item['query_id'] == qid][:3]]
    check_docs = {row['candidate_id'] for row in check_rows}
    check_terms = {}
    with tarfile.open(args.candidate_tar, 'r:*') as archive:
        for member in archive:
            if member.isfile() and member.name.endswith('.json') and Path(member.name).stem in check_docs:
                record = json.load(archive.extractfile(member))
                check_terms[Path(member.name).stem] = collections.Counter(tokens(record['fact']))
    scalar = BM25({'document_count': docs, 'average_length': avg_length,
                   'document_frequency': {k: v for k, v in doc_frequency.items() if v}}, 1.2, 0.75)
    errors = [abs(scalar.score(qterms[qids.index(row['query_id'])], check_terms[row['candidate_id']]) - row['bm25_score'])
              for row in check_rows]
    if len(errors) != 6 or max(errors) > 1e-8:
        raise ValueError('BM25 score check failed')
    args.output.mkdir(parents=True)
    for name, data in [('candidates.csv', chosen), ('bm25_window.csv', windows)]:
        fields = list(data[0])
        with (args.output / name).open('x', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields); writer.writeheader(); writer.writerows(data)
    missing = [row for row in chosen if not row['has_valid_subfacts']]
    info = {'purpose': 'paper_like_candidate_pool_approximation', 'test_queries': qids,
            'query_count': len(qids), 'corpus_documents': docs, 'additional_pairs': len(chosen),
            'missing_subfact_pairs': len(missing),
            'queries_with_missing_subfacts': len({row['query_id'] for row in missing}),
            'selection': {'window': 'one-based BM25 ranks 100 through 150 inclusive',
                          'sample_size': 10, 'seed': args.seed, 'exclude_already_judged': True,
                          'cache_based_replacement': False, 'tie_break': 'candidate_id_numeric_ascending'},
            'bm25': {'implementation': 'group okapi_log1p_idf', 'k1': 1.2, 'b': 0.75,
                     'query_field': 'fact', 'candidate_field': 'fact', 'tokenizer': 'jieba',
                     'jieba_version': importlib.metadata.version('jieba'), 'hmm': False,
                     'normalization': 'NFKC_lower', 'stopwords': None, 'average_length': avg_length},
            'versions': {'numpy': np.__version__, 'scipy': scipy.__version__},
            'inputs_sha256': {'candidate_tar': sha256_file(args.candidate_tar),
                              **{k: sha256_file(v) for k, v in paths.items()},
                              'test_scores': sha256_file(args.test_scores)},
            'candidates_sha256': sha256_file(args.output / 'candidates.csv'),
            'window_sha256': sha256_file(args.output / 'bm25_window.csv'),
            'scalar_score_check': {'pairs': len(errors), 'max_abs_difference': max(errors)},
            'seconds': round(time.perf_counter() - started, 2),
            'note': 'BM25 and random sample are reconstructed; author ranking and exact sample unavailable.'}
    (args.output / 'metadata.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
