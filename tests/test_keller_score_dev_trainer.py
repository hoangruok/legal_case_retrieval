import contextlib
import csv
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class FakeDataset:
    def __init__(self, args, queries, docs, items, tokenizer, data_mode):
        self.items = items

    def __getitem__(self, index):
        return self.items[index]


class FakeCollator:
    def __init__(self, args, tokenizer):
        pass

    def __call__(self, items):
        return {'x': torch.tensor([float(items[0]['did'][0])])}


class FakeModel(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return {'scores': x * self.weight}


class TrainerScoresTest(unittest.TestCase):
    def test_scores_only_dev_and_rejects_wrong_model_hash(self):
        transformers = types.ModuleType('transformers')
        transformers.__version__ = 'fake'
        transformers.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda _: None)
        hub = types.ModuleType('huggingface_hub')
        hub.snapshot_download = lambda **kwargs: 'local'
        compatibility = types.ModuleType('keller_global_trainer_smoke')
        compatibility.load_model_compat = lambda _: types.SimpleNamespace(KELLER=FakeModel)
        patches = {'transformers': transformers, 'huggingface_hub': hub,
                   'keller_global_trainer_smoke': compatibility}
        with patch.dict(sys.modules, patches), tempfile.TemporaryDirectory() as tmp:
            spec = importlib.util.spec_from_file_location('score_trainer_test',
                Path('scripts/keller_score_dev_trainer.py'))
            score = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(score)
            root = Path(tmp)
            paths = ['data/LeCaRD/query/query_fact.json', 'data/LeCaRD/candidates/doc_fact.json',
                     'data/LeCaRD/label/label_top30_dict.json', 'model/KELLER.py', 'dataset/KELLER.py']
            for name in paths:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
            dev = [str(i) for i in range(16)]
            fact = {'crime': '起因、经过、结果分别为：内容'}
            queries = {qid: fact for qid in dev}
            documents = {str(i): fact for i in range(33)}
            labels = {qid: {str(i): i % 4 for i in range(33 if qid == '0' else 30)} for qid in dev}
            labels['test'] = {'999': 3}
            for name, data in zip(paths, [queries, documents, labels]):
                (root / name).write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
            for name in paths[3:]:
                (root / name).write_text('test', encoding='utf-8')
            split = root / 'split.json'
            split.write_text(json.dumps({'dev': dev, 'test': ['test']}), encoding='utf-8')
            run = root / 'run'
            checkpoint = run / 'checkpoint-80'
            checkpoint.mkdir(parents=True)
            manifest = {'author_commit': score.AUTHOR_COMMIT,
                        'author_code_sha256': {n: score.sha256_file(root / n) for n in paths[3:]},
                        'backbone': 'CSHaitao/SAILER_zh', 'model_revision': 'revision',
                        'max_crime_num': 4, 'max_length': 512}
            (run / 'run_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            (checkpoint / 'trainer_state.json').write_text(json.dumps({'global_step': 80}), encoding='utf-8')
            torch.save({'original.weight': torch.tensor(2.0)}, checkpoint / 'pytorch_model.bin')
            digest = score.sha256_file(checkpoint / 'pytorch_model.bin')
            dataset = types.SimpleNamespace(CustomDataset=FakeDataset, CustomDataCollator=FakeCollator)
            argv = ['test', '--repo', str(root), '--run', str(run), '--split', str(split),
                    '--output', str(root / 'out'), '--step', '80', '--model-sha256', digest]
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(sys, 'argv', argv))
                stack.enter_context(patch.object(score.subprocess, 'check_output', return_value=score.AUTHOR_COMMIT))
                stack.enter_context(patch.object(score, 'load_module', return_value=dataset))
                stack.enter_context(patch.object(torch.cuda, 'is_available', return_value=True))
                stack.enter_context(patch.object(torch.cuda, 'get_device_name', return_value='fake'))
                stack.enter_context(patch.object(torch.Tensor, 'cuda', lambda self: self))
                stack.enter_context(patch.object(torch.nn.Module, 'cuda', lambda self: self))
                stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
                score.main()
                with (root / 'out/dev16_scores_step80.csv').open(encoding='utf-8', newline='') as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), 483)
                self.assertEqual({r['query_id'] for r in rows}, set(dev))
                self.assertEqual(len({(r['query_id'], r['candidate_id']) for r in rows}), 483)
                self.assertEqual(float(rows[32]['score']), 64.0)
                argv[argv.index('--output') + 1] = str(root / 'wrong')
                argv[argv.index('--model-sha256') + 1] = '0' * 64
                with self.assertRaisesRegex(ValueError, 'Checkpoint hash differs'):
                    score.main()


if __name__ == '__main__':
    unittest.main()
