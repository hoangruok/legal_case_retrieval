"""Train KELLER trên một GPU; lưu checkpoint và đánh giá validation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

from keller_train_smoke import AUTHOR_COMMIT, load_module, prepare_training_data, sha256_file


def load_validation_labels(path, query_ids, documents):
    labels = {qid: {} for qid in query_ids}
    with path.open(encoding='utf-8-sig') as f:
        for line in f:
            if not line.strip():
                continue
            qid, _, did, rel = line.split()
            if qid in labels:
                rel = int(rel)
                if did in labels[qid] and labels[qid][did] != rel:
                    raise ValueError(f'Conflicting label: {qid}/{did}')
                labels[qid][did] = rel
    for qid, pairs in labels.items():
        if not pairs or not any(v >= 2 for v in pairs.values()):
            raise ValueError(f'Validation query without positives: {qid}')
        missing = [did for did in pairs if not documents.get(did)]
        if missing:
            raise ValueError(f'Validation query {qid}: {len(missing)} candidates without valid subfacts')
    return labels


def ranking_metrics(rows):
    """MAP với nhãn >=2 và NDCG@10 dùng nhãn gốc."""
    if not rows:
        raise ValueError('Empty validation ranking')
    def candidate_key(item):
        try:
            identifier = (0, int(item[0]))
        except ValueError:
            identifier = (1, item[0])
        return (-item[1], identifier)
    ordered = sorted(rows, key=candidate_key)
    relevant = sum(label >= 2 for _, _, label in rows)
    if not relevant:
        raise ValueError('Validation query without positive labels')
    found, precision_sum = 0, 0.0
    for rank, (_, _, label) in enumerate(ordered, 1):
        if label >= 2:
            found += 1
            precision_sum += found / rank
    ideal = sorted((label for _, _, label in rows), reverse=True)
    dcg = sum(label / math.log2(rank + 2) for rank, (_, _, label) in enumerate(ordered[:10]))
    idcg = sum(label / math.log2(rank + 2) for rank, label in enumerate(ideal[:10]))
    return precision_sum / relevant, dcg / idcg if idcg else 0.0


def evaluate(model, dataset_module, model_args, tokenizer, queries, documents, labels, device):
    model.eval()
    collator = dataset_module.CustomDataCollator(model_args, tokenizer)
    results = []
    import torch
    with torch.no_grad():
        for qid in sorted(labels):
            candidates = [{'qid': qid, 'did': [did], 'rel': rel} for did, rel in labels[qid].items()]
            dataset = dataset_module.CustomDataset(model_args, queries, documents, candidates,
                                                   tokenizer, data_mode='Test')
            rows = []
            for i, item in enumerate(candidates):
                batch = collator([dataset[i]])
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                scores = model(**batch)['scores']
                score = float(scores.reshape(-1)[0])
                if not math.isfinite(score):
                    raise RuntimeError(f'Non-finite validation score: {qid}/{item["did"][0]}')
                rows.append((item['did'][0], score, item['rel']))
            results.append(ranking_metrics(rows))
    model.train()
    return {'map': sum(x[0] for x in results) / len(results),
            'ndcg10': sum(x[1] for x in results) / len(results), 'queries': len(results)}


def save_checkpoint(path, state):
    import torch
    temporary = path.with_name(path.name + '.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--steps', type=int, default=10)
    parser.add_argument('--save-every', type=int, default=5)
    parser.add_argument('--eval-every', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--val-queries', type=int, default=2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.save_every, args.eval_every, args.val_queries) < 1 or args.batch_size < 2 or not 8 <= args.max_length <= 512:
        parser.error('Invalid parameters')
    if args.save_every != args.eval_every:
        parser.error('save-every and eval-every must match')
    if args.output.exists():
        raise FileExistsError(args.output)
    commit = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != AUTHOR_COMMIT:
        raise ValueError(f'Unexpected author commit: {commit}')
    import torch
    import transformers
    from transformers import AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    if not hasattr(transformers, 'BertLayer'):
        from transformers.models.bert.modeling_bert import BertLayer
        transformers.BertLayer = BertLayer
    dataset_module = load_module('keller_author_dataset', args.repo / 'dataset/KELLER.py')
    model_module = load_module('keller_author_model', args.repo / 'model/KELLER.py')
    queries, documents, groups, train_qids, val_qids, paths = prepare_training_data(args.repo, args.seed)
    if len(train_qids) < args.batch_size or len(val_qids) < args.val_queries:
        raise ValueError('Not enough train or validation queries')
    selected_val = val_qids[:args.val_queries]
    validation = load_validation_labels(paths['labels'], selected_val, documents)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)
    pairs = [pair for qid in sorted(train_qids) for pair in groups[qid]]
    if len(pairs) % args.batch_size == 1:
        raise ValueError('Last batch would contain one pair; choose another batch size')
    epoch_steps = math.ceil(len(pairs) / args.batch_size)
    if args.steps != epoch_steps:
        raise ValueError(f'One epoch requires {epoch_steps} steps for {len(pairs)} pairs')
    order = list(range(len(pairs)))
    rng.shuffle(order)
    cursor = 0
    backbone = 'CSHaitao/SAILER_zh'
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model_args = SimpleNamespace(max_crime_num=4, max_fact_len=args.max_length,
                                 Model_name='KELLER', PLM_path=backbone, negative_cross_device=False)
    model = model_module.KELLER(model_args).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    collator = dataset_module.CustomDataCollator(model_args, tokenizer)
    config = {'author_commit': commit, 'backbone': backbone, 'batch_size': args.batch_size,
              'max_length': args.max_length, 'seed': args.seed, 'val_queries': selected_val,
              'save_every': args.save_every, 'eval_every': args.eval_every,
              'tokenizer_revision': tokenizer.init_kwargs.get('_commit_hash'),
              'model_revision': getattr(getattr(model.Encoder, 'config', None), '_commit_hash', None),
              'torch_version': str(torch.__version__), 'transformers_version': transformers.__version__,
              'files_sha256': {name: sha256_file(path) for name, path in paths.items()},
              'author_code_sha256': {name: sha256_file(args.repo / name)
                                      for name in ('model/KELLER.py', 'dataset/KELLER.py')},
              'training': 'FP32, one GPU, AdamW 1e-5, shuffled positive pairs, one epoch, no scheduler',
              'train_pair_count': len(pairs), 'sampler_version': 'pair_shuffle_epoch_v1',
              'validation': 'LeCaRDv2 train holdout, MAP label>=2, NDCG@10 raw labels',
              'warning': 'Query-only split; document and cross-dataset overlap not fully checked.'}
    start_step, best_map = 0, -1.0
    if args.resume:
        previous_best = args.resume.parent / 'best_model.pt'
        if not previous_best.is_file():
            raise FileNotFoundError('best_model.pt must accompany the checkpoint')
        checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        if checkpoint['config'] != config:
            raise ValueError('Checkpoint configuration differs')
        model.load_state_dict(checkpoint['model'], strict=True)
        optimizer.load_state_dict(checkpoint['optimizer'])
        rng.setstate(checkpoint['rng'])
        order = checkpoint['pair_order']
        cursor = checkpoint['pair_cursor']
        if sorted(order) != list(range(len(pairs))) or not 0 <= cursor <= len(pairs):
            raise ValueError('Invalid pair sampler state')
        torch.set_rng_state(checkpoint['torch_rng'])
        torch.cuda.set_rng_state_all(checkpoint['cuda_rng'])
        start_step, best_map = checkpoint['step'], checkpoint['best_map']
        if start_step >= args.steps:
            raise ValueError('steps must exceed the saved step')
    args.output.mkdir(parents=True, exist_ok=False)
    if args.resume:
        shutil.copy2(previous_best, args.output / 'best_model.pt')
    with (args.output / 'config.json').open('x', encoding='utf-8') as f:
        json.dump({**config, 'total_steps': args.steps, 'resume_step': start_step,
                   'gpu': torch.cuda.get_device_name(0),
                   'parameters': sum(p.numel() for p in model.parameters()),
                   'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad)},
                  f, ensure_ascii=False, indent=2)
    with (args.output / 'split.json').open('x', encoding='utf-8') as f:
        json.dump({'train': sorted(train_qids), 'validation': sorted(val_qids),
                   'validation_used': selected_val}, f, ensure_ascii=False, indent=2)
    model.train()
    started = time.perf_counter()
    with (args.output / 'training.csv').open('x', encoding='utf-8', newline='', buffering=1) as f:
        writer = csv.DictWriter(f, fieldnames=['step', 'loss', 'grad_norm', 'elapsed_seconds', 'gpu_peak_mib', 'val_map', 'val_ndcg10'])
        writer.writeheader()
        for step in range(start_step + 1, args.steps + 1):
            indices = order[cursor:cursor + args.batch_size]
            if len(indices) < 2:
                raise RuntimeError('Invalid batch size')
            batch_labels = [pairs[i] for i in indices]
            cursor += len(indices)
            dataset = dataset_module.CustomDataset(model_args, queries, documents, batch_labels, tokenizer, data_mode='Train')
            batch = collator([dataset[i] for i in range(len(dataset))])
            batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at step {step}')
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad):
                raise RuntimeError(f'Non-finite gradient at step {step}')
            optimizer.step()
            torch.cuda.synchronize()
            row = {'step': step, 'loss': float(loss.detach()), 'grad_norm': float(grad),
                   'elapsed_seconds': round(time.perf_counter() - started, 2),
                   'gpu_peak_mib': round(torch.cuda.max_memory_allocated() / 1024**2, 1),
                   'val_map': '', 'val_ndcg10': ''}
            if step % args.eval_every == 0 or step == args.steps:
                metrics = evaluate(model, dataset_module, model_args, tokenizer, queries, documents, validation, 'cuda')
                row['val_map'], row['val_ndcg10'] = metrics['map'], metrics['ndcg10']
                if metrics['map'] > best_map:
                    best_map = metrics['map']
                    save_checkpoint(args.output / 'best_model.pt', {'model': model.state_dict(), 'step': step,
                                                                    'val_map': best_map, 'config': config})
                state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'step': step,
                         'best_map': best_map, 'config': config, 'rng': rng.getstate(),
                         'pair_order': order, 'pair_cursor': cursor,
                         'torch_rng': torch.get_rng_state(), 'cuda_rng': torch.cuda.get_rng_state_all()}
                save_checkpoint(args.output / 'checkpoint.pt', state)
            writer.writerow(row)
            print(f"step {step}: loss={row['loss']:.6g}, grad={row['grad_norm']:.6g}, val_map={row['val_map']}", flush=True)
    if cursor != len(pairs):
        raise RuntimeError('Epoch did not cover all pairs')
    print('Pairs:', cursor, '/', len(pairs))
    print('Checkpoint:', args.output / 'checkpoint.pt')


if __name__ == '__main__':
    main()
