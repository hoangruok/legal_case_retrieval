"""Kiểm tra trùng dữ liệu train và test LeCaRDv2 của KELLER."""
import argparse
import collections
import hashlib
import json
import tarfile
import unicodedata
from pathlib import Path

from keller_train_smoke import prepare_training_data, sha256_file, valid_subfacts


def normalized(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--checkpoint-metadata', type=Path, required=True)
    parser.add_argument('--candidate-tar', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.manifest.read_text(encoding='utf-8-sig'))
    metadata = json.loads(args.checkpoint_metadata.read_text(encoding='utf-8-sig'))
    manifest_lf = args.manifest.read_bytes().replace(b'\r\n', b'\n')
    if hashlib.sha256(manifest_lf).hexdigest() != metadata['run_manifest_sha256']:
        raise ValueError('Manifest does not match checkpoint metadata')
    _, _, groups, train, validation, paths = prepare_training_data(args.repo, manifest['seed'])
    if sorted(train) != manifest['train_queries'] or sorted(validation) != manifest['validation_queries']:
        raise ValueError('Prepared split does not match manifest')
    if any(sha256_file(path) != manifest['data_sha256'][name] for name, path in paths.items()):
        raise ValueError('Training data does not match manifest')
    base = args.repo / 'data/LeCaRDv2'
    train_rows = jsonl(paths['train_query'])
    test_path = base / 'query/test_query.jsonl'
    test_rows = jsonl(test_path)
    train_ids = {str(row['id']) for row in train_rows}
    test_ids = {str(row['id']) for row in test_rows}
    if len(train_ids) != len(train_rows) or len(test_ids) != len(test_rows):
        raise ValueError('Duplicate query IDs')
    selected = set(train)
    def text_map(rows, include):
        result = collections.defaultdict(set)
        for row in rows:
            if str(row['id']) in include and isinstance(row.get('fact'), str) and row['fact'].strip():
                result[normalized(row['fact'])].add(str(row['id']))
        return result
    selected_text = text_map(train_rows, selected)
    test_text = text_map(test_rows, test_ids)
    raw_query_overlaps = sum(1 for row in test_rows if row.get('fact') and normalized(row['fact']) in selected_text)
    qfacts = json.loads(paths['query_subfacts'].read_text(encoding='utf-8-sig'))
    def facts(qid):
        return tuple(sorted((key, normalized(value)) for key, value in valid_subfacts(qfacts.get(qid)).items()))
    train_facts = {facts(qid) for qid in selected if facts(qid)}
    subfact_overlaps = sum(1 for qid in test_ids if facts(qid) and facts(qid) in train_facts)
    train_docs = {pair['did'][0] for qid in train for pair in groups[qid]}
    test_pairs = []
    with paths['labels'].open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():
                qid, _, did, rel = line.split()
                if qid in test_ids:
                    test_pairs.append((qid, did, int(rel)))
    test_docs = {did for _, did, _ in test_pairs}
    target_docs = train_docs | test_docs
    raw = {}
    with tarfile.open(args.candidate_tar, 'r:*') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('.json'):
                continue
            did = Path(member.name).stem
            if did in target_docs:
                doc = json.load(archive.extractfile(member))
                fact = doc.get('fact')
                if isinstance(fact, str) and fact.strip():
                    raw[did] = normalized(fact)
    if set(raw) != target_docs:
        raise ValueError(f'Missing candidate facts: {len(target_docs - set(raw))}')
    train_doc_texts = collections.defaultdict(set)
    for did in train_docs:
        train_doc_texts[raw[did]].add(did)
    different_id_matches = sum(1 for did in test_docs
                               if raw[did] in train_doc_texts and
                               (did not in train_doc_texts[raw[did]] or len(train_doc_texts[raw[did]]) > 1))
    shared_docs = train_docs & test_docs
    shared_pairs = [row for row in test_pairs if row[1] in shared_docs]
    result = {
        'checkpoint_model_sha256': metadata['checkpoint_model_sha256'],
        'manifest_lf_sha256': hashlib.sha256(manifest_lf).hexdigest(),
        'train_query_sha256': sha256_file(paths['train_query']),
        'test_query_sha256': sha256_file(test_path),
        'labels_sha256': sha256_file(paths['labels']),
        'candidate_tar_sha256': sha256_file(args.candidate_tar),
        'train_file_queries': len(train_ids), 'test_file_queries': len(test_ids),
        'train_test_query_id_overlap': len(train_ids & test_ids),
        'selected_train_queries': len(selected), 'validation_queries': len(validation),
        'selected_train_test_id_overlap': len(selected & test_ids),
        'validation_test_id_overlap': len(set(validation) & test_ids),
        'test_query_exact_matches_selected_train': raw_query_overlaps,
        'test_query_subfacts_exact_matches_selected_train': subfact_overlaps,
        'train_positive_pairs': sum(len(groups[qid]) for qid in train),
        'train_positive_document_ids': len(train_docs),
        'test_labeled_pairs': len(test_pairs), 'test_labeled_document_ids': len(test_docs),
        'shared_document_ids': len(shared_docs), 'test_pairs_using_shared_document': len(shared_pairs),
        'test_queries_with_shared_document': len({q for q, _, _ in shared_pairs}),
        'different_document_ids_with_same_fact': different_id_matches,
        'test_queries_matching_train_candidate_fact': sum(1 for text in test_text if text in train_doc_texts),
        'test_documents_matching_train_query_fact': sum(1 for did in test_docs if raw[did] in selected_text),
        'normalization': 'NFKC and remove whitespace; exact matches only',
        'not_checked': ['Near duplicates', 'Prior SAILER pretraining', 'Semantic overlap'],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
