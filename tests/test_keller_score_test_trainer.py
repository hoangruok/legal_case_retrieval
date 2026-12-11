import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))


class TestCandidatePreparation(unittest.TestCase):
    def test_uses_candidate_ids_and_rejects_missing_subfacts(self):
        transformers = types.ModuleType('transformers')
        transformers.AutoTokenizer = object
        hub = types.ModuleType('huggingface_hub')
        hub.snapshot_download = lambda **kwargs: None
        compatibility = types.ModuleType('keller_global_trainer_smoke')
        compatibility.load_model_compat = lambda _: None
        with patch.dict(sys.modules, {'transformers': transformers, 'huggingface_hub': hub,
                                      'keller_global_trainer_smoke': compatibility}):
            spec = importlib.util.spec_from_file_location('score_test_trainer',
                Path('scripts/keller_score_test_trainer.py'))
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            ids = [str(i) for i in range(27)]
            fact = {'crime': '起因、经过、结果分别为：内容'}
            data = {
                'query_fact.json': {qid: fact for qid in ids},
                'doc_fact.json': {'10': fact, '11': fact},
                # Giá trị nhãn cố tình khác kiểu số: chỉ được dùng key.
                'label_top30_dict.json': {qid: {'10': object(), '11': object()} for qid in ids},
            }
            with patch.object(module, 'read_json', side_effect=lambda p: data[p.name]):
                queries, docs, pairs, _ = module.prepare_test(Path('source'), ids)
                self.assertEqual(len(queries), 27)
                self.assertEqual(len(pairs), 54)
                self.assertEqual(set(docs), {'10', '11'})
                del data['doc_fact.json']['11']
                with self.assertRaisesRegex(ValueError, 'Missing document subfacts'):
                    module.prepare_test(Path('source'), ids)


if __name__ == '__main__':
    unittest.main()
