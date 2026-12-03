import unittest
from scripts.select_crowded_recall_candidates import select


def candidate(name, filename, count=6, width=.02):
    return {'id': name, 'source_filename': filename, 'width': 640, 'height': 640,
            'license': 'CC BY 4.0', 'license_evidence': {'path': 'readme'},
            'mapped_boxes': [{'bbox': [.5, .5, width, width], 'class_id': 0}] * count}


class SelectionTests(unittest.TestCase):
    def test_preaugmentation_variants_not_counted_twice(self):
        rows = [candidate('a', 'original.rf.abc.jpg'), candidate('b', 'original.rf.def.jpg')]
        selected, reasons = select(rows, 100)
        self.assertEqual(len(selected), 1)
        self.assertEqual(reasons['same_preaugmentation_filename'], 1)

    def test_small_crowded_and_license_requirements(self):
        missing_license = candidate('c', 'c.jpg')
        missing_license.pop('license_evidence')
        selected, _ = select([candidate('a', 'a.jpg', 2), candidate('b', 'b.jpg', width=.2), missing_license], 100)
        self.assertEqual(selected, [])

    def test_rank_limit_and_unapproved_status(self):
        rows = [candidate('a', 'a.jpg', 6), candidate('b', 'b.jpg', 8)]
        rows[1]['accepted'] = True
        selected, _ = select(rows, 1)
        self.assertEqual(selected[0]['id'], 'b')
        self.assertFalse(selected[0]['accepted'])
        self.assertIsNone(selected[0]['project_split'])
        self.assertTrue(rows[1]['accepted'])


if __name__ == '__main__':
    unittest.main()
