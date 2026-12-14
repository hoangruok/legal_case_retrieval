"""Xuất score LeCaRD 107 query từ checkpoint KELLER Trainer."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from keller_train_smoke import AUTHOR_COMMIT, load_module, sha256_file, valid_subfacts
from keller_score_dev import read_json
from keller_global_trainer_smoke import load_model_compat

EXPECTED_DATA_SHA256 = {
    'queries': 'd9647386b6f3501132558ac5bf225ed413ce945bde4fa6999cd73e23d02a0bde',
    'documents': '51f340664c5e3ae90b86703ca3743749877ccb8300950a796076ac9ad8870639',
    'labels': '149a4ea67d47640a97c2ec282b7e216d75292365b5e44fc6ab8459c5c35c9b0c',
}


def prepare_all(source, test_ids):
    """Lấy candidate có nhãn qua ID, không dùng giá trị nhãn."""
    if len(test_ids) != 107 or len(set(test_ids)) != 107:
        raise ValueError('Expected 107 distinct query IDs')
    files = {
        'queries': source / 'data/LeCaRD/query/query_fact.json',
        'documents': source / 'data/LeCaRD/candidates/doc_fact.json',
        'labels': source / 'data/LeCaRD/label/label_top30_dict.json',
    }
    raw_queries, raw_documents, labels = (read_json(files[k]) for k in ('queries', 'documents', 'labels'))
    queries = {qid: valid_subfacts(raw_queries.get(qid)) for qid in test_ids}
    missing_q = [qid for qid in test_ids if not queries[qid]]
    missing_ids = [qid for qid in test_ids if not isinstance(labels.get(qid), dict) or not labels[qid]]
    if missing_q or missing_ids:
        raise ValueError(f'Missing query subfacts: {missing_q}; missing candidate IDs: {missing_ids}')
    pairs = [(qid, str(cid)) for qid in test_ids for cid in labels[qid]]
    if len(pairs) != len(set(pairs)):
        raise ValueError('Duplicate query/candidate pairs')
    documents = {did: valid_subfacts(raw_documents.get(did)) for _, did in pairs}
    missing_docs = [did for did, facts in documents.items() if not facts]
    if missing_docs:
        raise ValueError(f'Missing document subfacts: {missing_docs[:10]}')
    return queries, documents, pairs, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--step', type=int, required=True)
    parser.add_argument('--model-sha256', required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    commit = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
    manifest_path = args.run / 'run_manifest.json'
    manifest = read_json(manifest_path)
    if commit != AUTHOR_COMMIT or manifest.get('author_commit') != commit:
        raise ValueError('Unexpected author commit')
    for name, digest in manifest['author_code_sha256'].items():
        if sha256_file(args.repo / name) != digest:
            raise ValueError(f'Author code differs: {name}')
    if manifest.get('backbone') != 'CSHaitao/SAILER_zh' or not manifest.get('model_revision'):
        raise ValueError('Unexpected backbone revision')
    checkpoint = args.run / f'checkpoint-{args.step}'
    model_path = checkpoint / 'pytorch_model.bin'
    if read_json(checkpoint / 'trainer_state.json').get('global_step') != args.step:
        raise ValueError('Checkpoint step differs')
    model_digest = sha256_file(model_path)
    if model_digest != args.model_sha256:
        raise ValueError(f'Checkpoint hash differs: {model_digest}')
    split = read_json(args.split)
    test_ids = [str(qid) for part in ('train', 'dev', 'test') for qid in split[part]]
    queries, documents, pairs, files = prepare_all(args.repo, test_ids)
    pool = read_json(args.pool)['pools']['easy']
    expected = {(str(qid), str(cid)) for qid, candidates in pool.items() for cid in candidates}
    if len(expected) != 3228 or set(pairs) != expected:
        raise ValueError('Candidate pool differs from group manifest')
    data_hashes = {name: sha256_file(path) for name, path in files.items()}
    if data_hashes != EXPECTED_DATA_SHA256:
        raise ValueError('LeCaRD data differs from the checked dev run')
    snapshot = snapshot_download(repo_id=manifest['backbone'], revision=manifest['model_revision'])
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model_args = SimpleNamespace(max_crime_num=manifest['max_crime_num'], max_fact_len=manifest['max_length'],
                                 Model_name='KELLER', PLM_path=snapshot, negative_cross_device=False)
    dataset_module = load_module('keller_author_dataset', args.repo / 'dataset/KELLER.py')
    model_module = load_model_compat(args.repo / 'model/KELLER.py')
    weights = torch.load(model_path, map_location='cpu', weights_only=True)
    if not weights or any(not key.startswith('original.') for key in weights):
        raise ValueError('Unexpected Trainer checkpoint keys')
    model = model_module.KELLER(model_args)
    model.load_state_dict({key.removeprefix('original.'): value for key, value in weights.items()}, strict=True)
    model.cuda().eval()
    collator = dataset_module.CustomDataCollator(model_args, tokenizer)
    args.output.mkdir(parents=True)
    results = []
    started = time.perf_counter()
    with torch.no_grad():
        for qid in test_ids:
            items = [{'qid': q, 'did': [d], 'rel': 0} for q, d in pairs if q == qid]
            dataset = dataset_module.CustomDataset(model_args, queries, documents, items, tokenizer, data_mode='Test')
            for index, item in enumerate(items):
                batch = collator([dataset[index]])
                batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                scores = model(**batch)['scores'].reshape(-1)
                if scores.numel() != 1 or not torch.isfinite(scores).all():
                    raise RuntimeError(f'Invalid score: {qid}/{item["did"][0]}')
                results.append({'query_id': qid, 'candidate_id': item['did'][0], 'score': float(scores[0])})
            print(f'{qid}: {len(items)} cặp', flush=True)
    if len(results) != len(pairs):
        raise RuntimeError('Incomplete scores')
    scores_path = args.output / f'lecard107_scores_step{args.step}.csv'
    with scores_path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id', 'candidate_id', 'score'])
        writer.writeheader()
        writer.writerows(results)
    metadata = {
        'author_commit': commit, 'checkpoint_step': args.step, 'checkpoint_model_sha256': model_digest,
        'run_manifest_sha256': sha256_file(manifest_path), 'model_revision': manifest['model_revision'],
        'torch_version': str(torch.__version__), 'transformers_version': transformers.__version__,
        'gpu': torch.cuda.get_device_name(0), 'query_count': len(test_ids), 'pair_count': len(results),
        'query_ids': test_ids, 'data_sha256': data_hashes,
        'pool_sha256': sha256_file(args.pool),
        'split_sha256': sha256_file(args.split), 'scores_sha256': sha256_file(scores_path),
        'seconds': round(time.perf_counter() - started, 2),
        'notes': ['Chỉ lấy ID candidate từ file nhãn; không dùng giá trị nhãn hay tính metric.',
                  'Chưa kiểm tra file candidate gốc; cần đối chiếu pool chung trước khi chấm.'],
    }
    with (args.output / 'metadata.json').open('x', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print('Output:', args.output, flush=True)


if __name__ == '__main__':
    main()
