"""Kiểm tra huấn luyện KELLER trên một GPU với code mô hình của tác giả."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace


AUTHOR_COMMIT = 'a7cc63c022ba322ef113014e9d54f6f0c60d7654'


def valid_subfacts(value):
    if not isinstance(value, dict):
        return {}
    selected = {}
    for crime, text in value.items():
        if not isinstance(text, str):
            continue
        if (text.split('：', 1)[0].endswith('起因、经过、结果分别为')
                and not all(x in text for x in ['起因：无', '经过：无', '结果：无'])
                and '抱歉' not in text):
            selected[crime] = text.split('：', 1)[-1]
    return selected


def read_json(path):
    with path.open(encoding='utf-8-sig') as f:
        return json.load(f)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_training_data(root, seed):
    """Tạo cặp như code tác giả, chia theo query trước lần kiểm tra."""
    base = root / 'data' / 'LeCaRDv2'
    paths = {
        'train_query': base / 'query/train_query.jsonl',
        'query_subfacts': base / 'query/query_fact.json',
        'doc_subfacts': base / 'candidates/doc_fact.json',
        'labels': base / 'label/relevence.trec',
    }
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    ids = []
    with paths['train_query'].open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                if 'id' in row and 'fact' in row:
                    ids.append(str(row['id']))
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate train query IDs')
    query_raw = read_json(paths['query_subfacts'])
    doc_raw = read_json(paths['doc_subfacts'])
    queries = {qid: valid_subfacts(query_raw.get(qid)) for qid in ids}
    documents = {str(did): valid_subfacts(value) for did, value in doc_raw.items()}
    labels = {}
    id_set = set(ids)
    with paths['labels'].open(encoding='utf-8-sig') as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                continue
            fields = line.split()
            if len(fields) != 4:
                raise ValueError(f'Invalid label line: {number}')
            qid, _, did, rel = fields
            if qid in id_set:
                row = labels.setdefault(qid, {})
                rel = int(rel)
                if did in row and row[did] != rel:
                    raise ValueError(f'Conflicting label line: {number}')
                row[did] = rel
    groups = {}
    for qid in ids:
        row = labels.get(qid, {})
        if not queries[qid] or not row:
            continue
        selected = {3} if 3 in row.values() else {2, 3}
        pairs = [{'qid': qid, 'did': [did]} for did, rel in row.items()
                 if rel in selected and documents.get(did)]
        if pairs:
            groups[qid] = pairs
    if len(groups) < 3:
        raise ValueError('Not enough eligible queries')
    qids = sorted(groups)
    random.Random(seed).shuffle(qids)
    val_count = max(1, round(len(qids) * 0.10))
    val_qids, train_qids = qids[:val_count], qids[val_count:]
    return queries, documents, groups, train_qids, val_qids, paths


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=5)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--max-length', type=int, default=128)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 2 or not 8 <= args.max_length <= 512:
        parser.error('Invalid training parameters')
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
    # BertLayer is imported but not used by the author's model.
    if not hasattr(transformers, 'BertLayer'):
        from transformers.models.bert.modeling_bert import BertLayer
        transformers.BertLayer = BertLayer
    dataset_module = load_module('keller_author_dataset', args.repo / 'dataset/KELLER.py')
    model_module = load_module('keller_author_model', args.repo / 'model/KELLER.py')
    queries, documents, groups, train_qids, val_qids, paths = prepare_training_data(args.repo, args.seed)
    if len(train_qids) < args.batch_size:
        raise ValueError('Not enough train queries for the batch')
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    rng = random.Random(args.seed)
    model_name = 'CSHaitao/SAILER_zh'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model_args = SimpleNamespace(max_crime_num=4, max_fact_len=args.max_length,
                                 Model_name='KELLER', PLM_path=model_name,
                                 negative_cross_device=False)
    model = model_module.KELLER(model_args).cuda()
    model.train()
    collator = dataset_module.CustomDataCollator(model_args, tokenizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5, weight_decay=0.01)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'train_query_ids': sorted(train_qids), 'validation_query_ids': sorted(val_qids)}
    with (args.output / 'split.json').open('x', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    metadata = {
        'purpose': 'technical_smoke_test', 'author_commit': commit,
        'backbone': model_name, 'tokenizer_revision': tokenizer.init_kwargs.get('_commit_hash'),
        'batch_size': args.batch_size, 'max_length': args.max_length, 'max_crime_num': 4,
        'steps': args.steps, 'seed': args.seed, 'optimizer': 'AdamW', 'learning_rate': 1e-5,
        'torch_version': str(torch.__version__), 'transformers_version': transformers.__version__,
        'gpu': torch.cuda.get_device_name(0), 'train_queries': len(train_qids),
        'validation_queries': len(val_qids),
        'files_sha256': {name: sha256_file(path) for name, path in paths.items()},
        'notes': ['Single GPU, distinct query IDs in each batch, FP32.',
                  'Author model and collator; author code uses loss + fine_grained_loss.',
                  'Zero gradients are logged; non-finite gradients stop training.',
                  'Query-level split only; document and cross-dataset overlap not checked.',
                  'Short technical test, not an evaluation or full training run.'],
    }
    with (args.output / 'config.json').open('x', encoding='utf-8') as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)
    started = time.perf_counter()
    with (args.output / 'training.csv').open('x', encoding='utf-8', newline='', buffering=1) as f:
        writer = csv.DictWriter(f, fieldnames=['step', 'loss', 'grad_norm', 'elapsed_seconds', 'gpu_peak_mib'])
        writer.writeheader()
        for step in range(1, args.steps + 1):
            batch_qids = rng.sample(train_qids, args.batch_size)
            labels_batch = [rng.choice(groups[qid]) for qid in batch_qids]
            batch_data = dataset_module.CustomDataset(model_args, queries, documents, labels_batch,
                                                      tokenizer, data_mode='Train')
            batch = collator([batch_data[i] for i in range(len(batch_data))])
            batch = {key: value.cuda() if isinstance(value, torch.Tensor) else value
                     for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise RuntimeError(f'Non-finite loss at step {step}')
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError(
                    f'Non-finite gradient at step {step}: '
                    f'loss={loss.detach().item():.10g}, grad_norm={grad_norm.item()}, '
                    f'query_ids={batch_qids}'
                )
            optimizer.step()
            torch.cuda.synchronize()
            values = {'step': step, 'loss': float(loss.detach()), 'grad_norm': float(grad_norm),
                      'elapsed_seconds': round(time.perf_counter() - started, 2),
                      'gpu_peak_mib': round(torch.cuda.max_memory_allocated() / 1024**2, 1)}
            writer.writerow(values)
            print(f"step {step}: loss={values['loss']:.8g}, grad={values['grad_norm']:.8g}, "
                  f"GPU={values['gpu_peak_mib']:.0f} MiB", flush=True)
    checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                  'step': args.steps, 'metadata': metadata}
    temporary = args.output / 'checkpoint.tmp'
    torch.save(checkpoint, temporary)
    temporary.replace(args.output / 'checkpoint.pt')
    print('Checkpoint:', args.output / 'checkpoint.pt')


if __name__ == '__main__':
    main()
