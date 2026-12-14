"""Tính metric bằng code tác giả trên ranking LeCaRD."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--scores', type=Path, required=True)
    p.add_argument('--metadata', type=Path, required=True)
    p.add_argument('--pool', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    meta = json.loads(args.metadata.read_text(encoding='utf-8'))
    if sha256(args.scores) != meta['scores_sha256'] or sha256(args.pool) != meta['pool_sha256']:
        raise ValueError('Score or pool hash mismatch')
    labels_path = args.repo / 'data/LeCaRD/label/label_top30_dict.json'
    if sha256(labels_path) != meta['data_sha256']['labels']:
        raise ValueError('Label hash mismatch')
    labels = json.loads(labels_path.read_text(encoding='utf-8-sig'))
    pool = json.loads(args.pool.read_text(encoding='utf-8'))['pools']['easy']
    expected = {(str(q), str(d)) for q, ds in pool.items() for d in ds}
    rankings = {}
    with args.scores.open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            q, d, score = row['query_id'], row['candidate_id'], float(row['score'])
            if not math.isfinite(score) or d in rankings.setdefault(q, {}):
                raise ValueError(f'Invalid or duplicate score: {q}/{d}')
            rankings[q][d] = score
    actual = {(q, d) for q, docs in rankings.items() for d in docs}
    if len(rankings) != 107 or len(actual) != 3228 or actual != expected:
        raise ValueError('Incomplete scores')
    rankings = {q: dict(sorted(d.items(), key=lambda x: (x[1], x[0]), reverse=True))
                for q, d in rankings.items()}
    metric_file = args.repo / 'tools/Metrics.py'
    spec = importlib.util.spec_from_file_location('author_metrics', metric_file)
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    result = {}
    for name, excluded in [('all107', set()), ('without_6816_2403', {'6816', '2403'})]:
        selected = {q: docs for q, docs in rankings.items() if q not in excluded}
        result[name] = {'queries': len(selected), 'pairs': sum(map(len, selected.values())),
                        'metrics': metrics.compute_metrics_normal(selected, labels)}
    result['metadata'] = {'scores_sha256': sha256(args.scores),
                          'author_metrics_sha256': sha256(metric_file),
                          'checkpoint_model_sha256': meta['checkpoint_model_sha256'],
                          'note': 'Chấm pool easy; kết quả 105 query chỉ để đối chiếu, chưa xác nhận trùng giao thức paper.'}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
