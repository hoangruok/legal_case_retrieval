"""Kiểm tra checkpoint Trainer trên validation LeCaRDv2."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from keller_train_smoke import AUTHOR_COMMIT, load_module, prepare_training_data, sha256_file
from keller_global_trainer_smoke import load_model_compat
from keller_train_main import evaluate, load_validation_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--val-queries', type=int, default=1)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.val_queries < 1 or not torch.cuda.is_available():
        raise ValueError('A GPU and validation queries are required')
    commit = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
    manifest = json.loads((args.run / 'run_manifest.json').read_text(encoding='utf-8'))
    if commit != AUTHOR_COMMIT or manifest['author_commit'] != commit:
        raise ValueError('Unexpected source commit')
    for name, digest in manifest['author_code_sha256'].items():
        if sha256_file(args.repo / name) != digest:
            raise ValueError(f'Source file differs: {name}')
    queries, documents, _, _, val_qids, paths = prepare_training_data(args.repo, manifest['seed'])
    if sorted(val_qids) != manifest['validation_queries']:
        raise ValueError('Validation split differs')
    for name, path in paths.items():
        if sha256_file(path) != manifest['data_sha256'][name]:
            raise ValueError(f'Data differs: {name}')
    if args.val_queries > len(val_qids):
        raise ValueError('Not enough validation queries')
    labels = load_validation_labels(paths['labels'], val_qids[:args.val_queries], documents)
    snapshot = snapshot_download(repo_id=manifest['backbone'], revision=manifest['model_revision'])
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model_args = SimpleNamespace(max_crime_num=manifest['max_crime_num'], max_fact_len=manifest['max_length'],
                                 Model_name='KELLER', PLM_path=snapshot, negative_cross_device=False)
    dataset_module = load_module('keller_author_dataset', args.repo / 'dataset/KELLER.py')
    model_module = load_model_compat(args.repo / 'model/KELLER.py')
    state = torch.load(args.checkpoint / 'pytorch_model.bin', map_location='cpu', weights_only=True)
    if not state or any(not key.startswith('original.') for key in state):
        raise ValueError('Unexpected Trainer checkpoint keys')
    state = {key.removeprefix('original.'): value for key, value in state.items()}
    model = model_module.KELLER(model_args)
    model.load_state_dict(state, strict=True)
    model.cuda()
    metrics = evaluate(model, dataset_module, model_args, tokenizer, queries, documents, labels, 'cuda')
    result = {'checkpoint': str(args.checkpoint), 'metrics': metrics, 'query_ids': val_qids[:args.val_queries],
              'model_sha256': sha256_file(args.checkpoint / 'pytorch_model.bin')}
    output = args.output or args.run / f'validation_{args.checkpoint.name}_{args.val_queries}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Validation:', result, flush=True)


if __name__ == '__main__':
    main()
