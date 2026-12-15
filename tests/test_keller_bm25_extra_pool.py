import unittest

from scripts.keller_bm25_extra_pool import ranked_sample


class ExtraPoolTests(unittest.TestCase):
    def test_window_seed_and_judged_exclusion(self):
        ranking = [{'candidate_id': str(i), 'bm25_rank': i, 'bm25_score': 1 / i}
                   for i in range(1, 151)]
        judged = {'101', '102', '103'}
        selected = ranked_sample(ranking, judged, 42, '765')
        self.assertEqual(selected, ranked_sample(ranking, judged, 42, '765'))
        self.assertEqual(len(selected), 10)
        self.assertEqual(len({row['candidate_id'] for row in selected}), 10)
        self.assertTrue(all(100 <= row['bm25_rank'] <= 150 for row in selected))
        self.assertTrue(all(row['candidate_id'] not in judged for row in selected))

    def test_rejects_insufficient_unjudged_candidates(self):
        ranking = [{'candidate_id': str(i), 'bm25_rank': i} for i in range(1, 151)]
        with self.assertRaisesRegex(ValueError, 'Fewer than 10'):
            ranked_sample(ranking, {str(i) for i in range(100, 145)}, 42, '765')


if __name__ == '__main__':
    unittest.main()
