"""Xuất score dev16 từ checkpoint Trainer của KELLER."""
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

from keller_train_smoke import AUTHOR_COMMIT, load_module, sha256_file
from keller_score_dev import prepare_dev, read_json
from keller_global_trainer_smoke import load_model_compat


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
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
    trainer_state = read_json(checkpoint / 'trainer_state.json')
    if trainer_state.get('global_step') != args.step:
        raise ValueError('Checkpoint step differs')
    model_digest = sha256_file(model_path)
    if model_digest != args.model_sha256:
        raise ValueError(f'Checkpoint hash differs: {model_digest}')
    dev_ids = [str(qid) for qid in read_json(args.split)['dev']]
    queries, documents, pairs, files = prepare_dev(args.repo, dev_ids)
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
        for qid in dev_ids:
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
    scores_path = args.output / f'dev16_scores_step{args.step}.csv'
    with scores_path.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id', 'candidate_id', 'score'])
        writer.writeheader()
        writer.writerows(results)
    metadata = {
        'author_commit': commit, 'checkpoint_step': args.step, 'checkpoint_model_sha256': model_digest,
        'run_manifest_sha256': sha256_file(manifest_path), 'model_revision': manifest['model_revision'],
        'torch_version': str(torch.__version__), 'transformers_version': transformers.__version__,
        'gpu': torch.cuda.get_device_name(0), 'query_count': len(dev_ids), 'pair_count': len(results),
        'dev_ids': dev_ids, 'data_sha256': {name: sha256_file(path) for name, path in files.items()},
        'split_sha256': sha256_file(args.split), 'scores_sha256': sha256_file(scores_path),
        'seconds': round(time.perf_counter() - started, 2),
        'notes': ['Score cho các candidate có nhãn trong dev16; không tính metric.',
                  'Dùng ID nhãn LeCaRD của tác giả; cần đối chiếu candidate pool chung.',
                  'Không kiểm tra file candidate gốc trong lần chạy này.'],
    }
    with (args.output / 'metadata.json').open('x', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    print('Output:', args.output, flush=True)


if __name__ == '__main__':
    main()
