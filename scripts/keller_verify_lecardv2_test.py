"""Đối chiếu score, dữ liệu và metric của lượt Test160."""
import argparse
import collections
import csv
import hashlib
import json
import math
from pathlib import Path

from keller_score_lecardv2_test import prepare_test, validate_test_split
from keller_train_smoke import prepare_training_data, sha256_file


def metric_row(docs, labels, threshold):
    relevant = [labels[d] >= 2 if threshold else labels[d] in
                ({3} if 3 in labels.values() else {2, 3}) for d in docs]
    hits, total, reciprocal = 0, 0.0, 0.0
    for rank, hit in enumerate(relevant, 1):
        if hit:
            hits += 1
            total += hits / rank
            if not reciprocal:
                reciprocal = 1 / rank
    gains = [2 ** (labels[d] - 1) if labels[d] >= 1 else 0 for d in docs]
    ideal = sorted(gains, reverse=True)
    result = {'MAP': total / hits if hits else 0.0, 'MRR': reciprocal,
              'P@1': sum(relevant[:1]), 'P@3': sum(relevant[:3]) / 3}
    for k in (3, 5, 10, 20, 30):
        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))
        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal[:k]))
        result[f'NDCG@{k}'] = dcg / idcg if idcg else 0.0
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--scores-dir', type=Path, required=True)
    p.add_argument('--train-manifest', type=Path, required=True)
    p.add_argument('--checkpoint-metadata', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    score_path = args.scores_dir / 'test160_scores_step80.csv'
    meta = json.loads((args.scores_dir / 'metadata.json').read_text(encoding='utf-8-sig'))
    metrics = json.loads((args.scores_dir / 'metrics.json').read_text(encoding='utf-8-sig'))
    checkpoint = json.loads(args.checkpoint_metadata.read_text(encoding='utf-8-sig'))
    manifest = json.loads(args.train_manifest.read_text(encoding='utf-8-sig'))
    normalized = args.train_manifest.read_bytes().replace(b'\r\n', b'\n')
    manifest_digest = hashlib.sha256(normalized).hexdigest()
    if (manifest_digest != meta['run_manifest_sha256'] or
            manifest_digest != checkpoint['run_manifest_sha256'] or
            meta['checkpoint_model_sha256'] != checkpoint['checkpoint_model_sha256'] or
            meta['checkpoint_step'] != 80):
        raise ValueError('Checkpoint or manifest differs')
    if sha256_file(score_path) != meta['scores_sha256']:
        raise ValueError('Score hash differs')
    if sha256_file(args.repo / 'tools/Metrics.py') != meta['author_metrics_sha256']:
        raise ValueError('Author metric source differs')
    qids, _, _, labels, pairs, paths = prepare_test(args.repo)
    if any(sha256_file(path) != meta['data_sha256'][name] for name, path in paths.items()):
        raise ValueError('Dataset hashes differ')
    _, _, _, train, val, train_paths = prepare_training_data(args.repo, manifest['seed'])
    if (sorted(train) != manifest['train_queries'] or sorted(val) != manifest['validation_queries'] or
            any(sha256_file(path) != manifest['data_sha256'][name] for name, path in train_paths.items())):
        raise ValueError('Training split or files differ from manifest')
    validate_test_split(qids, manifest)
    if (meta.get('test_query_ids_disjoint_from_train_validation') is not True or
            meta['test_query_ids'] != qids or meta['query_count'] != len(qids) or
            meta['pair_count'] != len(pairs) or meta['pool'] != 'labeled_only_no_extra_bm25'):
        raise ValueError('Test metadata differs')
    scores = {q: {} for q in qids}
    with score_path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            q, d, value = row['query_id'], row['candidate_id'], float(row['score'])
            if q not in scores or d in scores[q] or not math.isfinite(value):
                raise ValueError(f'Invalid or duplicate score: {q}/{d}')
            scores[q][d] = value
    if any(set(scores[q]) != set(labels[q]) for q in qids):
        raise ValueError('Score candidate pool differs from labels')
    means = {'author_code_metrics': collections.defaultdict(float),
             'paper_positive_threshold_metrics': collections.defaultdict(float)}
    tie_queries = []
    for q in qids:
        if len(set(scores[q].values())) != len(scores[q]):
            tie_queries.append(q)
        docs = sorted(scores[q], key=lambda d: (scores[q][d], d), reverse=True)
        for variant, threshold in [('author_code_metrics', False), ('paper_positive_threshold_metrics', True)]:
            values = metric_row(docs, labels[q], threshold)
            for key in metrics[variant]:
                means[variant][key] += values[key] / len(qids)
    errors = {}
    for variant in means:
        errors[variant] = max(abs(means[variant][k] - float(v)) for k, v in metrics[variant].items())
        if errors[variant] > 1e-10:
            raise ValueError(f'Metric mismatch: {variant}')
    all_positive = [q for q in qids if all(v >= 2 for v in labels[q].values())]
    no_positive = [q for q in qids if not any(v >= 2 for v in labels[q].values())]
    if all_positive != metrics['all_labels_ge2_queries'] or no_positive != metrics['no_label_ge2_queries']:
        raise ValueError('Positive query counts differ')
    result = {'query_count': len(qids), 'pair_count': len(pairs),
              'score_sha256': sha256_file(score_path), 'manifest_sha256_lf': manifest_digest,
              'checkpoint_model_sha256': meta['checkpoint_model_sha256'],
              'test_ids_disjoint_from_train_validation': True,
              'metadata_data_hashes_match': True, 'score_pool_matches_labels': True,
              'author_metric_source_hash_matches': True, 'max_absolute_metric_error': errors,
              'score_tie_queries': tie_queries, 'all_positive_query_count': len(all_positive),
              'no_positive_query_ids': no_positive,
              'notes': ['Only labeled candidates; no extra BM25.',
                        'Author-code NDCG; two definitions of positive for MAP/P@3.']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
