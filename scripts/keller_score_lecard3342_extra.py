"""Chấm thêm BM25 cho LeCaRD và tính lại metric trên 107 query."""
import argparse
import csv
import json
import math
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from keller_train_smoke import AUTHOR_COMMIT, load_module, sha256_file, valid_subfacts
from keller_global_trainer_smoke import load_model_compat


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'run', 'output', 'sample', 'pool-metadata', 'scores', 'scores-metadata'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    old = json.loads(args.scores_metadata.read_text(encoding='utf8'))
    pool = json.loads(args.pool_metadata.read_text(encoding='utf8'))
    manifest_path = args.run / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    model_path = args.run / 'checkpoint-80/pytorch_model.bin'
    commit = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != AUTHOR_COMMIT or old['author_commit'] != commit or manifest['author_commit'] != commit:
        raise ValueError('Author commit mismatch')
    for name, digest in manifest['author_code_sha256'].items():
        if sha256_file(args.repo / name) != digest:
            raise ValueError(f'Author code mismatch: {name}')
    for path, expected in [(model_path, old['checkpoint_model_sha256']),
                           (manifest_path, old['run_manifest_sha256']),
                           (args.scores, old['scores_sha256']),
                           (args.sample, pool['outputs_sha256']['sample_cached.csv'])]:
        if sha256_file(path) != expected:
            raise ValueError(f'Hash mismatch: {path}')
    if json.loads((model_path.parent / 'trainer_state.json').read_text(encoding='utf8'))['global_step'] != 80:
        raise ValueError('Checkpoint step mismatch')
    base = args.repo / 'data/LeCaRD'
    paths = {'queries': base / 'query/query_fact.json', 'documents': base / 'candidates/doc_fact.json',
             'labels': base / 'label/label_top30_dict.json'}
    for name, path in paths.items():
        if sha256_file(path) != old['data_sha256'][name]:
            raise ValueError(f'Dataset hash mismatch: {name}')
    queries_raw = json.loads(paths['queries'].read_text(encoding='utf-8-sig'))
    docs_raw = json.loads(paths['documents'].read_text(encoding='utf-8-sig'))
    labels = json.loads(paths['labels'].read_text(encoding='utf-8-sig'))
    qids = old['query_ids']
    if len(qids) != 107 or len(set(qids)) != 107 or set(qids) != set(labels):
        raise ValueError('Query IDs mismatch')
    rankings = {q: {} for q in qids}
    with args.scores.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            q, did, score = row['query_id'], row['candidate_id'], float(row['score'])
            if q not in rankings or did not in labels[q] or did in rankings[q] or not math.isfinite(score):
                raise ValueError(f'Invalid old score: {q}/{did}')
            rankings[q][did] = score
    if sum(map(len, rankings.values())) != 3228 or any(set(rankings[q]) != set(labels[q]) for q in qids):
        raise ValueError('Existing scores do not match labels')
    with args.sample.open(encoding='utf8', newline='') as f:
        sample = list(csv.DictReader(f))
    if len(sample) != 10 or len({r['candidate_id'] for r in sample}) != 10:
        raise ValueError('Expected 10 unique candidates')
    if len(labels['3342']) != 30 or set(labels['3342'].values()) != {3}:
        raise ValueError('Query 3342 is not all-positive')
    query = valid_subfacts(queries_raw.get('3342'))
    docs = {}
    for row in sample:
        did = row['candidate_id']
        if row['query_id'] != '3342' or did in labels['3342'] or not 100 <= int(row['bm25_rank']) <= 150:
            raise ValueError(f'Invalid sample: {did}')
        docs[did] = valid_subfacts(docs_raw.get(did))
        if not docs[did]:
            raise ValueError(f'Missing subfacts: {did}')
    if not query:
        raise ValueError('Missing query subfacts')
    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    snapshot = snapshot_download(repo_id=manifest['backbone'], revision=manifest['model_revision'])
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    config = SimpleNamespace(max_crime_num=manifest['max_crime_num'], max_fact_len=manifest['max_length'],
                             Model_name='KELLER', PLM_path=snapshot, negative_cross_device=False)
    dataset_module = load_module('author_dataset', args.repo / 'dataset/KELLER.py')
    model_module = load_model_compat(args.repo / 'model/KELLER.py')
    weights = torch.load(model_path, map_location='cpu', weights_only=True)
    if not weights or any(not k.startswith('original.') for k in weights):
        raise ValueError('Unexpected checkpoint keys')
    model = model_module.KELLER(config)
    model.load_state_dict({k.removeprefix('original.'): v for k, v in weights.items()}, strict=True)
    model.cuda().eval()
    collator = dataset_module.CustomDataCollator(config, tokenizer)
    items = [{'qid': '3342', 'did': [r['candidate_id']], 'rel': 0} for r in sample]
    dataset = dataset_module.CustomDataset(config, {'3342': query}, docs, items, tokenizer, data_mode='Test')
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    extra_path = args.output / 'extra_scores.csv'
    with extra_path.open('x', encoding='utf8', newline='') as f, torch.no_grad():
        writer = csv.DictWriter(f, fieldnames=['query_id', 'candidate_id', 'score'])
        writer.writeheader()
        for index, item in enumerate(items):
            batch = collator([dataset[index]])
            batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            score = float(model(**batch)['scores'].reshape(-1)[0])
            if not math.isfinite(score):
                raise ValueError('Non-finite score')
            did = item['did'][0]
            rankings['3342'][did] = score
            labels['3342'][did] = 0  # Unjudged candidate, assumed 0 for this evaluation.
            writer.writerow({'query_id': '3342', 'candidate_id': did, 'score': score})
    all_path = args.output / 'combined_scores.csv'
    with all_path.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id', 'candidate_id', 'score'])
        writer.writeheader()
        for q in qids:
            writer.writerows({'query_id': q, 'candidate_id': d, 'score': s} for d, s in rankings[q].items())
    ranked = {q: dict(sorted(row.items(), key=lambda item: (item[1], item[0]), reverse=True))
              for q, row in rankings.items()}
    metric_path = args.repo / 'tools/Metrics.py'
    if sha256_file(metric_path) != 'fc67f18b4a8f1e5a5f0441d0a7ef05d3dfa1d6ca147d6e2e6cbea9fcef22b5ba':
        raise ValueError('Author metric code mismatch')
    author = load_module('author_metrics', metric_path)
    result = {'query_count': 107, 'original_pairs': 3228, 'extra_pairs': 10,
              'author_code_metrics': author.compute_metrics_normal(ranked, labels),
              'note': 'BM25 reconstructed; sample restricted to available subfacts; unjudged candidates assumed 0.'}
    (args.output / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    meta = {'author_commit': commit, 'checkpoint_sha256': sha256_file(model_path),
            'original_scores_sha256': sha256_file(args.scores), 'sample_sha256': sha256_file(args.sample),
            'pool_metadata_sha256': sha256_file(args.pool_metadata), 'metric_code_sha256': sha256_file(metric_path),
            'extra_scores_sha256': sha256_file(extra_path), 'combined_scores_sha256': sha256_file(all_path),
            'torch': str(torch.__version__), 'transformers': transformers.__version__,
            'gpu': torch.cuda.get_device_name(0), 'seconds': round(time.perf_counter() - started, 2)}
    (args.output / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
