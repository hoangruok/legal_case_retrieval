"""Chấm checkpoint KELLER trên test LeCaRDv2 với candidate có nhãn."""
import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from keller_train_smoke import AUTHOR_COMMIT, load_module, sha256_file, valid_subfacts


def prepare_test(repo):
    base = repo / 'data/LeCaRDv2'
    paths = {'test_query': base / 'query/test_query.jsonl',
             'query_subfacts': base / 'query/query_fact.json',
             'doc_subfacts': base / 'candidates/doc_fact.json',
             'labels': base / 'label/relevence.trec'}
    qids = []
    with paths['test_query'].open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                qids.append(str(json.loads(line)['id']))
    if len(qids) != 160 or len(set(qids)) != 160:
        raise ValueError('Expected 160 unique test queries')
    with paths['query_subfacts'].open(encoding='utf-8-sig') as f:
        raw_queries = json.load(f)
    with paths['doc_subfacts'].open(encoding='utf-8-sig') as f:
        raw_docs = json.load(f)
    queries = {q: valid_subfacts(raw_queries.get(q)) for q in qids}
    if any(not facts for facts in queries.values()):
        raise ValueError('Missing valid query subfacts')
    labels = {q: {} for q in qids}
    with paths['labels'].open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():
                continue
            q, _, did, rel = line.split()
            if q in labels:
                if did in labels[q]:
                    raise ValueError(f'Duplicate label: {q}/{did}')
                labels[q][did] = int(rel)
    if any(not row for row in labels.values()):
        raise ValueError('Missing test labels')
    pairs = [(q, did, rel) for q in qids for did, rel in labels[q].items()]
    if len(pairs) != 4795:
        raise ValueError(f'Unexpected number of pairs: {len(pairs)}')
    documents = {did: valid_subfacts(raw_docs.get(did)) for _, did, _ in pairs}
    if any(not facts for facts in documents.values()):
        raise ValueError('Missing valid candidate subfacts')
    return qids, queries, documents, labels, pairs, paths


def score_and_metrics(rankings, labels, metrics):
    # Reproduce the score/id descending tie-break in the public author code.
    ranked = {q: dict(sorted(row.items(), key=lambda x: (x[1], x[0]), reverse=True))
              for q, row in rankings.items()}
    author = metrics.compute_metrics_normal(ranked, labels)
    aps, precisions = [], []
    for q, docs in ranked.items():
        hits, precision_sum = 0, 0.0
        positives = sum(rel >= 2 for rel in labels[q].values())
        for rank, did in enumerate(docs, 1):
            if labels[q][did] >= 2:
                hits += 1
                precision_sum += hits / rank
        aps.append(precision_sum / positives if positives else 0.0)
        precisions.append(sum(labels[q][did] >= 2 for did in list(docs)[:3]) / 3)
    paper_threshold = {key: author[key] for key in ('NDCG@3', 'NDCG@5', 'NDCG@10')}
    paper_threshold.update({'MAP': sum(aps) / len(aps), 'P@3': sum(precisions) / len(precisions)})
    return author, paper_threshold


def validate_test_split(qids, manifest):
    test_ids = set(qids)
    overlap = test_ids & (set(manifest['train_queries']) | set(manifest['validation_queries']))
    if overlap:
        raise ValueError(f'Test query IDs overlap training or validation: {sorted(overlap)}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model-sha256', required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    commit = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
    manifest_path = args.run / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if commit != AUTHOR_COMMIT or manifest['author_commit'] != commit:
        raise ValueError('Unexpected source commit')
    for name, digest in manifest['author_code_sha256'].items():
        if sha256_file(args.repo / name) != digest:
            raise ValueError(f'Author code differs: {name}')
    qids, queries, docs, labels, pairs, paths = prepare_test(args.repo)
    validate_test_split(qids, manifest)
    train_path = args.repo / 'data/LeCaRDv2/query/train_query.jsonl'
    if sha256_file(train_path) != manifest['data_sha256']['train_query']:
        raise ValueError('Train query file differs from manifest')
    for name in ('query_subfacts', 'doc_subfacts', 'labels'):
        if sha256_file(paths[name]) != manifest['data_sha256'][name]:
            raise ValueError(f'Data differs from train: {name}')
    checkpoint = args.run / 'checkpoint-80'
    state_path = checkpoint / 'pytorch_model.bin'
    if sha256_file(state_path) != args.model_sha256:
        raise ValueError('Unexpected checkpoint hash')
    if json.loads((checkpoint / 'trainer_state.json').read_text(encoding='utf-8'))['global_step'] != 80:
        raise ValueError('Unexpected checkpoint step')
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    from keller_global_trainer_smoke import load_model_compat
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    snapshot = snapshot_download(repo_id=manifest['backbone'], revision=manifest['model_revision'])
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    config = SimpleNamespace(max_crime_num=manifest['max_crime_num'], max_fact_len=manifest['max_length'],
                             Model_name='KELLER', PLM_path=snapshot, negative_cross_device=False)
    dataset_module = load_module('keller_author_dataset', args.repo / 'dataset/KELLER.py')
    model_module = load_model_compat(args.repo / 'model/KELLER.py')
    state = torch.load(state_path, map_location='cpu', weights_only=True)
    if not state or any(not key.startswith('original.') for key in state):
        raise ValueError('Unexpected Trainer checkpoint keys')
    model = model_module.KELLER(config)
    model.load_state_dict({key.removeprefix('original.'): value for key, value in state.items()}, strict=True)
    model.cuda().eval()
    collator = dataset_module.CustomDataCollator(config, tokenizer)
    args.output.mkdir(parents=True)
    score_path = args.output / 'test160_scores_step80.csv'
    rankings = {}
    started = time.perf_counter()
    with score_path.open('x', encoding='utf-8', newline='', buffering=1) as f, torch.no_grad():
        writer = csv.DictWriter(f, fieldnames=['query_id', 'candidate_id', 'score'])
        writer.writeheader()
        for number, q in enumerate(qids, 1):
            items = [{'qid': q, 'did': [did], 'rel': rel} for did, rel in labels[q].items()]
            dataset = dataset_module.CustomDataset(config, queries, docs, items, tokenizer, data_mode='Test')
            rankings[q] = {}
            for i, item in enumerate(items):
                batch = collator([dataset[i]])
                batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                score = float(model(**batch)['scores'].reshape(-1)[0])
                if not math.isfinite(score):
                    raise ValueError(f'Non-finite score: {q}/{item["did"][0]}')
                did = item['did'][0]
                rankings[q][did] = score
                writer.writerow({'query_id': q, 'candidate_id': did, 'score': score})
            print(f'{number}/{len(qids)} · {q}: {len(items)}', flush=True)
    metrics_path = args.repo / 'tools/Metrics.py'
    metrics = load_module('keller_author_metrics', metrics_path)
    author, threshold = score_and_metrics(rankings, labels, metrics)
    result = {'query_count': len(qids), 'pair_count': len(pairs),
              'author_code_metrics': author, 'paper_positive_threshold_metrics': threshold,
              'all_labels_ge2_queries': [q for q in qids if all(r >= 2 for r in labels[q].values())],
              'no_label_ge2_queries': [q for q in qids if not any(r >= 2 for r in labels[q].values())],
              'note': 'Candidate có nhãn; chưa bổ sung 10 candidate BM25 cho query toàn positive.'}
    (args.output / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    metadata = {'author_commit': commit, 'checkpoint_step': 80, 'checkpoint_model_sha256': args.model_sha256,
                'model_revision': manifest['model_revision'], 'run_manifest_sha256': sha256_file(manifest_path),
                'data_sha256': {name: sha256_file(path) for name, path in paths.items()},
                'author_metrics_sha256': sha256_file(metrics_path), 'scores_sha256': sha256_file(score_path),
                'torch_version': str(torch.__version__), 'transformers_version': transformers.__version__,
                'gpu': torch.cuda.get_device_name(0), 'seconds': round(time.perf_counter() - started, 2),
                'test_query_ids': qids, 'query_count': len(qids), 'pair_count': len(pairs),
                'test_query_ids_disjoint_from_train_validation': True,
                'pool': 'labeled_only_no_extra_bm25'}
    (args.output / 'metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
