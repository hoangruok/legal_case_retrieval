"""Chấm thêm candidate BM25 và tính metric trên pool LeCaRDv2 mở rộng."""
import argparse
import csv
import json
import math
import subprocess
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from keller_train_smoke import AUTHOR_COMMIT, load_module, sha256_file, valid_subfacts
from keller_score_lecardv2_test import prepare_test, score_and_metrics, validate_test_split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('repo', 'run', 'output', 'sample', 'sample-metadata', 'test-scores', 'test-metadata'):
        p.add_argument('--' + name, type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest_path = args.run / 'run_manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    test_meta = json.loads(args.test_metadata.read_text(encoding='utf8'))
    sample_meta = json.loads(args.sample_metadata.read_text(encoding='utf8'))
    commit = subprocess.check_output(['git', '-C', str(args.repo), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != AUTHOR_COMMIT or manifest['author_commit'] != commit or test_meta['author_commit'] != commit:
        raise ValueError('Unexpected author commit')
    for name, digest in manifest['author_code_sha256'].items():
        if sha256_file(args.repo / name) != digest:
            raise ValueError(f'Author code mismatch: {name}')
    if sha256_file(args.test_scores) != test_meta['scores_sha256']:
        raise ValueError('Test score hash mismatch')
    if sha256_file(args.sample) != sample_meta['candidates_sha256']:
        raise ValueError('Candidate sample hash mismatch')
    model_path = args.run / 'checkpoint-80/pytorch_model.bin'
    if sha256_file(model_path) != test_meta['checkpoint_model_sha256']:
        raise ValueError('Checkpoint mismatch')
    if sha256_file(manifest_path) != test_meta['run_manifest_sha256']:
        raise ValueError('Training manifest mismatch')
    qids, queries, docs, labels, pairs, paths = prepare_test(args.repo)
    validate_test_split(qids, manifest)
    if set(qids) != set(test_meta['test_query_ids']):
        raise ValueError('Test queries mismatch')
    for name, path in paths.items():
        if sha256_file(path) != test_meta['data_sha256'][name]:
            raise ValueError(f'Data hash mismatch: {name}')
    with args.test_scores.open(encoding='utf8', newline='') as f:
        original = list(csv.DictReader(f))
    rankings = {q: {} for q in qids}
    for row in original:
        q, did, score = row['query_id'], row['candidate_id'], float(row['score'])
        if q not in rankings or did not in labels[q] or did in rankings[q] or not math.isfinite(score):
            raise ValueError(f'Invalid original score {q}/{did}')
        rankings[q][did] = score
    if any(set(rankings[q]) != set(labels[q]) for q in qids):
        raise ValueError('Original score pool is incomplete')
    with args.sample.open(encoding='utf8', newline='') as f:
        extra = list(csv.DictReader(f))
    target = {q for q in qids if all(v >= 2 for v in labels[q].values())}
    counts = Counter(row['query_id'] for row in extra)
    if len(extra) != 470 or set(counts) != target or any(n != 10 for n in counts.values()):
        raise ValueError('Unexpected extra candidate count')
    with paths['doc_subfacts'].open(encoding='utf-8-sig') as f:
        raw_docs = json.load(f)
    seen = set()
    for row in extra:
        q, did = row['query_id'], row['candidate_id']
        if (q, did) in seen or did in labels[q] or not 100 <= int(row['bm25_rank']) <= 150:
            raise ValueError(f'Invalid extra candidate {q}/{did}')
        seen.add((q, did))
        docs[did] = valid_subfacts(raw_docs.get(did))
        if not docs[did]:
            raise ValueError(f'Missing valid subfacts: {did}')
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
    state = torch.load(model_path, map_location='cpu', weights_only=True)
    if not state or any(not key.startswith('original.') for key in state):
        raise ValueError('Unexpected checkpoint keys')
    model = model_module.KELLER(config)
    model.load_state_dict({key.removeprefix('original.'): value for key, value in state.items()}, strict=True)
    model.cuda().eval()
    collator = dataset_module.CustomDataCollator(config, tokenizer)
    args.output.mkdir(parents=True)
    score_path = args.output / 'extra_scores.csv'
    start = time.perf_counter()
    with score_path.open('x', encoding='utf8', newline='', buffering=1) as f, torch.no_grad():
        writer = csv.DictWriter(f, fieldnames=['query_id', 'candidate_id', 'score'])
        writer.writeheader()
        for q in qids:
            items = [{'qid': q, 'did': [row['candidate_id']], 'rel': 0} for row in extra if row['query_id'] == q]
            if not items:
                continue
            dataset = dataset_module.CustomDataset(config, queries, docs, items, tokenizer, data_mode='Test')
            for i, item in enumerate(items):
                batch = collator([dataset[i]])
                batch = {k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                score = float(model(**batch)['scores'].reshape(-1)[0])
                if not math.isfinite(score):
                    raise ValueError('Non-finite score')
                did = item['did'][0]
                rankings[q][did] = score
                labels[q][did] = 0  # Unjudged; a documented evaluation assumption.
                writer.writerow({'query_id': q, 'candidate_id': did, 'score': score})
            print(f'{q}: {len(items)} extra candidates scored', flush=True)
    combined = args.output / 'combined_scores.csv'
    with combined.open('x', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['query_id', 'candidate_id', 'score'])
        writer.writeheader()
        for q in qids:
            writer.writerows({'query_id': q, 'candidate_id': did, 'score': score} for did, score in rankings[q].items())
    metrics_path = args.repo / 'tools/Metrics.py'
    if sha256_file(metrics_path) != test_meta['author_metrics_sha256']:
        raise ValueError('Author metrics hash mismatch')
    author, threshold = score_and_metrics(rankings, labels, load_module('author_metrics', metrics_path))
    result = {'query_count': len(qids), 'original_pairs': len(original), 'extra_pairs': len(extra),
              'author_code_metrics': author, 'paper_positive_threshold_metrics': threshold,
              'note': 'Pool xấp xỉ: BM25 dựng lại; chọn trong candidate có cache; candidate chưa có nhãn được quy ước 0.'}
    (args.output / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    meta = {'checkpoint_model_sha256': sha256_file(model_path), 'test_scores_sha256': sha256_file(args.test_scores),
            'sample_sha256': sha256_file(args.sample), 'sample_metadata_sha256': sha256_file(args.sample_metadata),
            'extra_scores_sha256': sha256_file(score_path), 'combined_scores_sha256': sha256_file(combined),
            'torch_version': str(torch.__version__), 'transformers_version': transformers.__version__,
            'gpu': torch.cuda.get_device_name(0), 'seconds': round(time.perf_counter() - start, 2),
            'caveats': sample_meta['caveats']}
    (args.output / 'metadata.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
