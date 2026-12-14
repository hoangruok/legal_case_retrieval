import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class GlobalCollatorTest(unittest.TestCase):
    def test_merges_in_rank_order_and_rejects_incomplete_batch(self):
        module_name = 'transformers.modeling_outputs'
        fake = types.ModuleType(module_name)
        fake.SequenceClassifierOutput = object
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
        try:
            with patch.dict(sys.modules, {module_name: fake}):
                spec = importlib.util.spec_from_file_location('global_components_test',
                    Path('scripts/keller_global_trainer_components.py'))
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
            collator = module.GlobalCollator(lambda items: items, batch_size=2)
            def gather(groups, local):
                groups[:] = [local, [{'qid': '3'}, {'qid': '4'}]]
            with patch.object(module.dist, 'is_initialized', return_value=True), \
                 patch.object(module.dist, 'get_world_size', return_value=2), \
                 patch.object(module.dist, 'all_gather_object', side_effect=gather):
                output = collator([{'qid': '1'}, {'qid': '2'}])
                self.assertEqual([item['qid'] for item in output], ['1', '2', '3', '4'])
                with self.assertRaisesRegex(RuntimeError, 'complete batches'):
                    collator([{'qid': '1'}])
        finally:
            sys.path.pop(0)


if __name__ == '__main__':
    unittest.main()
