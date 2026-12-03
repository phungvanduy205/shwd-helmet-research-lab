import tempfile
import unittest
from pathlib import Path

from scripts import capacity_experiment as runner


class CapacityExperimentTests(unittest.TestCase):
    def test_training_does_not_expose_test_and_keeps_budget(self):
        config = runner.data_config(Path('dataset').resolve())
        self.assertNotIn('test', config)
        self.assertEqual(config['names'], {0: 'hat', 1: 'person'})
        self.assertTrue(config['train'].endswith('images/train'))
        self.assertTrue(config['val'].endswith('images/val'))
        options = runner.options(Path('run').resolve(), hours=3)
        self.assertEqual(options['time'], 3)
        self.assertEqual(options['imgsz'], 960)
        self.assertEqual(options['split'], 'val')
        self.assertEqual(options['save_period'], 1)
        for hours in (0, -1, float('nan'), True, 5):
            with self.subTest(hours=hours), self.assertRaises(ValueError):
                runner.options(Path('run'), hours=hours)

    def test_loader_rejects_missing_extra_or_cross_split_paths(self):
        runner.check_paths(['a', 'b'], ['v'], ['a', 'b'], ['v'])
        for train, val in ((['a'], ['v']), (['a', 'a', 'b'], ['v']),
                           (['a', 'b'], ['v', 'a']), (['a', 'b'], ['a'])):
            with self.subTest(train=train, val=val), self.assertRaises(ValueError):
                runner.check_paths(train, val, ['a', 'b'], ['v'])

    def test_ontology_gate_rejects_coco_weights_as_candidate(self):
        with self.assertRaises(ValueError):
            runner.check_ontology({0: 'person', 1: 'bicycle'})
        runner.check_ontology({0: 'hat', 1: 'person'})

    def test_existing_outputs_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'runs/existing').mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                runner.output_path(root, 'existing')


if __name__ == '__main__':
    unittest.main()
