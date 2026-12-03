import csv
import json
import tempfile
import unittest
from pathlib import Path

from backend.quality_metrics import assess_run
from scripts.evaluate_expansion_v4 import make_comparison, write_report, assess_stretch


class ExpansionEvaluationTests(unittest.TestCase):
    def row(self, role, value, sha='a'*64):
        row={'id':role,'model':'YOLOv8','role':role,'split':'test','datasetManifestSha':sha,
             'checkpointSha256':'b'*64,'aggregate':dict.fromkeys(('precision','recall','map50','map5095'),value)}
        row['assessment']=assess_run(row)
        return row

    def test_true_signed_percentage_point_changes(self):
        rows=[self.row('baseline',.9),self.row('expanded',.95)]
        change=make_comparison(rows)[0]['changes']['map50']
        self.assertAlmostEqual(change['deltaPercentagePoints'],5)
        self.assertEqual(change['direction'],'better')
        rows[1]=self.row('expanded',.88)
        self.assertEqual(make_comparison(rows)[0]['changes']['map50']['direction'],'worse')

    def test_different_cohort_refused(self):
        with self.assertRaises(ValueError):
            make_comparison([self.row('baseline',.9),self.row('expanded',.95,'c'*64)])

    def test_incomplete_pair_is_not_invented(self):
        self.assertEqual(make_comparison([self.row('baseline',.9)]),[])

    def test_stretch_goals_use_measured_values(self):
        rows=assess_stretch(self.row('expanded',.95))
        self.assertEqual(next(m for m in rows if m['metric']=='map50')['status'],'fail')
        self.assertEqual(next(m for m in rows if m['metric']=='small_objects_ap')['status'],'missing')

    def test_report_preserves_missing_metrics_and_rejection(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp);rows=[self.row('expanded',.95)]
            write_report(out,rows,'a'*64)
            result=json.loads((out/'report.json').read_text())
            self.assertFalse(result['runs'][0]['assessment']['summary']['accepted'])
            with (out/'metrics.csv').open(encoding='utf-8-sig') as f: metrics=list(csv.DictReader(f))
            self.assertEqual(len(metrics),len(rows[0]['assessment']['rows'])+len(assess_stretch(rows[0])))
            camera=next(m for m in metrics if m['metric']=='camera_fps')
            self.assertEqual(camera['value'],'')
            self.assertEqual(camera['status'],'missing')
            if (out/'report.docx').exists():
                import zipfile
                with zipfile.ZipFile(out/'report.docx') as z:self.assertIsNone(z.testzip())


if __name__=='__main__':unittest.main()
