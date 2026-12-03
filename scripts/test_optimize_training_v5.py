"""Guard train-only sampling and immutable review provenance without GPU work."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from scripts import optimize_training_v5 as workflow


class SamplingReviewTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root/'dataset'
        self.out = self.root/'output'
        self.out.mkdir()
        self.sha = 'a'*64
        self.hashes = {'YOLO11':'b'*64}
        self.manifest = [dict(id=i, split=s, image=f'images/{s}/{i}.jpg')
                         for i,s in [('a','train'),('b','train'),('v','val'),('t','test')]]
        self.sampling = {'datasetManifestSha':self.sha, 'sourceWeightsSha256':self.hashes,
                         'selected':[{'id':'a'}]}
        self.freeze()
        patcher = patch.object(workflow, 'DATASET', self.data)
        patcher.start()
        self.addCleanup(patcher.stop)

    def freeze(self, **review_updates):
        workflow.atomic_json(self.out/'sampling.json', self.sampling)
        review = dict(approvedForTraining=True, approvedIds=['a'], excludeIds=[],
                      samplingSha256=workflow.sha256_file(self.out/'sampling.json'))
        review.update(review_updates)
        workflow.atomic_json(self.out/'review.json', review)

    def prepare(self):
        return workflow.prepare_sampling(self.out,self.manifest,self.sha,self.hashes)

    def test_only_train_is_repeated_and_idempotent(self):
        config = self.prepare()
        text = (self.out/'train.txt').read_text()
        self.assertEqual(len(text.splitlines()),4)
        self.assertEqual(sum(x.endswith('/a.jpg') for x in text.splitlines()),3)
        self.assertNotIn('/val/',text)
        self.assertNotIn('/test/',text)
        self.assertEqual(config,self.prepare())

    def test_holdout_candidate_rejected(self):
        self.sampling['selected'] = [{'id':'v'}]
        self.freeze(approvedIds=['v'])
        with self.assertRaisesRegex(ValueError,'non-train'):
            self.prepare()


    def test_duplicate_candidate_rejected(self):
        self.sampling['selected'] = [{'id':'a'},{'id':'a'}]
        self.freeze()
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            self.prepare()

    def test_review_hash_cannot_be_reused(self):
        self.freeze(samplingSha256='c'*64)
        with self.assertRaisesRegex(ValueError,'stale'):
            self.prepare()

    def test_unreviewed_candidates_are_not_repeated(self):
        self.sampling['selected'] = [{'id':'a'}, {'id':'b'}]
        self.freeze(approvedIds=['a'], excludeIds=[])
        self.prepare()
        text = (self.out/'train.txt').read_text()
        self.assertEqual(sum(x.endswith('/a.jpg') for x in text.splitlines()), 3)
        self.assertEqual(sum(x.endswith('/b.jpg') for x in text.splitlines()), 1)

    def test_approved_and_excluded_overlap_rejected(self):
        self.freeze(approvedIds=['a'], excludeIds=['a'])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            self.prepare()

    def test_changed_source_rejected(self):
        self.sampling['sourceWeightsSha256'] = {'YOLO11':'d'*64}
        self.freeze()
        with self.assertRaisesRegex(ValueError,'provenance'):
            self.prepare()

    def test_exclusions_do_not_delete_original_training_images(self):
        self.freeze(approvedIds=[], excludeIds=['a'])
        self.prepare()
        self.assertEqual(len((self.out/'train.txt').read_text().splitlines()),2)

    def test_modified_train_list_rejected(self):
        self.prepare()
        (self.out/'train.txt').write_text('foreign.jpg\n')
        with self.assertRaisesRegex(ValueError,'changed'):
            self.prepare()


class EpochProgressTests(unittest.TestCase):
    def test_post_training_validation_is_not_an_extra_epoch(self):
        trainer=SimpleNamespace(epoch=0,epochs=1)
        def final_eval():
            return workflow.should_record_epoch(trainer)
        self.assertFalse(final_eval())
        self.assertTrue(workflow.should_record_epoch(trainer))
        trainer.epoch=1
        self.assertFalse(workflow.should_record_epoch(trainer))


if __name__ == '__main__':
    unittest.main()
