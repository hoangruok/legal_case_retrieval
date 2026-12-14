"""Xuất điểm KELLER cho các cặp có nhãn trong dev LeCaRD."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from keller_train_smoke import AUTHOR_COMMIT, load_module, sha256_file, valid_subfacts


def read_json(path):
    with path.open(encoding='utf-8-sig') as f:
        return json.load(f)


def prepare_dev(source, dev_ids):
    """Chỉ lấy ID dev và candidate có nhãn; không chấm test."""
    files = {
        'queries': source / 'data/LeCaRD/query/query_fact.json',
        'documents': source / 'data/LeCaRD/candidates/doc_fact.json',
        'labels': source / 'data/LeCaRD/label/label_top30_dict.json',
    }
    raw_queries, raw_documents, labels = (read_json(files[k]) for k in ('queries', 'documents', 'labels'))
    if len(dev_ids) != 16 or len(set(dev_ids)) != 16:
        raise ValueError('Expected 16 distinct dev query IDs')
    queries = {qid: valid_subfacts(raw_queries.get(qid)) for qid in dev_ids}
    missing_q = [qid for qid in dev_ids if not queries[qid] or not isinstance(labels.get(qid), dict) or not labels[qid]]
    if missing_q:
        raise ValueError(f'Missing query subfacts or labels: {missing_q}')
    pairs = []
    doc_ids = set()
    for qid in dev_ids:
        for did, rel in labels[qid].items():
            if isinstance(rel, bool) or rel not in (0, 1, 2, 3):
                raise ValueError(f'Invalid label: {qid}/{did}')
            did = str(did)
            pairs.append((qid, did))
            doc_ids.add(did)
    if len(pairs) != len(set(pairs)):
        raise ValueError('Duplicate query/candidate pairs')
    if len(pairs) != 483:
        raise ValueError(f'Expected 483 labeled pairs, found {len(pairs)}')
    documents = {did: valid_subfacts(raw_documents.get(did)) for did in doc_ids}
    missing_d = [did for did, value in documents.items() if not value]
    if missing_d:
        raise ValueError(f'Missing document subfacts: {missing_d[:10]}')
    return queries, documents, pairs, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--split', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--expected-step', type=int, default=1921)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    commit = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != AUTHOR_COMMIT:
        raise ValueError(f'Unexpected author commit: {commit}')
    split = read_json(args.split)
    dev_ids = [str(qid) for qid in split['dev']]
    queries, documents, pairs, files = prepare_dev(args.repo, dev_ids)

    import torch
    import transformers
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if not hasattr(transformers, 'BertLayer'):
        from transformers.models.bert.modeling_bert import BertLayer
        transformers.BertLayer = BertLayer
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if config.get('author_commit') != commit:
        raise ValueError('Checkpoint author commit does not match')
    for name, digest in config['author_code_sha256'].items():
        if sha256_file(args.repo / name) != digest:
            raise ValueError(f'Author code differs: {name}')
    if checkpoint.get('step') != args.expected_step or config.get('sampler_version') != 'pair_shuffle_epoch_v1':
        raise ValueError(f'Unexpected checkpoint; expected step {args.expected_step}')
    if config.get('backbone') != 'CSHaitao/SAILER_zh' or not config.get('model_revision'):
        raise ValueError('Unexpected backbone or missing revision')
    backbone = config['backbone']
    revision = config['model_revision']
    snapshot = snapshot_download(repo_id=backbone, revision=revision)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model_args = SimpleNamespace(max_crime_num=4, max_fact_len=int(config['max_length']),
                                 Model_name='KELLER', PLM_path=snapshot, negative_cross_device=False)
    dataset_module = load_module('keller_author_dataset', args.repo / 'dataset/KELLER.py')
    model_module = load_module('keller_author_model', args.repo / 'model/KELLER.py')
    model = model_module.KELLER(model_args)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.cuda().eval()
    collator = dataset_module.CustomDataCollator(model_args, tokenizer)
    args.output.mkdir(parents=True)
    results = []
    start = time.perf_counter()
    with torch.no_grad():
        for qid in dev_ids:
            items = [{'qid': q, 'did': [d], 'rel': 0} for q, d in pairs if q == qid]
            dataset = dataset_module.CustomDataset(model_args, queries, documents, items,
                                                    tokenizer, data_mode='Test')
            for idx, item in enumerate(items):
                batch = collator([dataset[idx]])
                batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                scores = model(**batch)['scores'].reshape(-1)
                if scores.numel() != 1 or not torch.isfinite(scores).all():
                    raise RuntimeError(f'Invalid score: {qid}/{item["did"][0]}')
                results.append({'query_id': qid, 'candidate_id': item['did'][0], 'score': float(scores[0])})
            print(f'{qid}: {len(items)} cặp', flush=True)
    if len(results) != len(pairs):
        raise RuntimeError('Incomplete scores')
    scores_path = args.output / 'dev16_scores.csv'
    with scores_path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id', 'candidate_id', 'score'])
        writer.writeheader()
        writer.writerows(results)
    metadata = {
        'author_commit': commit, 'checkpoint_sha256': sha256_file(args.checkpoint),
        'checkpoint_step': checkpoint['step'], 'checkpoint_val_map': checkpoint.get('val_map'),
        'model_revision': revision, 'training_tokenizer_revision': config.get('tokenizer_revision'),
        'tokenizer_note': 'Training did not record tokenizer revision; evaluation uses the model revision.',
        'torch_version': str(torch.__version__), 'transformers_version': transformers.__version__,
        'gpu': torch.cuda.get_device_name(0), 'query_count': len(dev_ids), 'pair_count': len(results),
        'dev_ids': dev_ids, 'data_sha256': {name: sha256_file(path) for name, path in files.items()},
        'split_sha256': sha256_file(args.split), 'scores_sha256': sha256_file(scores_path),
        'seconds': round(time.perf_counter() - start, 2),
        'notes': ['Author LeCaRD label IDs; compared with group labels in previous audit.',
                  'Original candidate files not checked in this run; validate coverage with group evaluator.',
                  'Scores only, no metrics or test labels.'],
    }
    with (args.output / 'metadata.json').open('x', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print('File:', scores_path)


if __name__ == '__main__':
    main()
