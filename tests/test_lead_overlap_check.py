import json
import tempfile
import unittest
from pathlib import Path

from scripts.lead_overlap_check import normalize, read_array


class LeadOverlapCheckTests(unittest.TestCase):
    def test_read_array_across_chunk_boundary(self):
        records = [{"query": "x" * (1024 * 1024 + 37)}, {"query": "\u5c3e"}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.json"
            path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            self.assertEqual(list(read_array(path)), records)

    def test_rejects_incomplete_array(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "records.json"
            path.write_text('[{"query": "x"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Incomplete JSON array"):
                list(read_array(path))

    def test_normalizes_unicode_and_whitespace(self):
        self.assertEqual(normalize("\uff21 \n B"), "AB")


if __name__ == "__main__":
    unittest.main()
