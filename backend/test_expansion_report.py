import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from backend import expansion_report as module


class ExpansionReportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.sha='a'*64
        self.write('datasets/shwd_construction_v4/audit.json',
                   {'state':'passed','manifestSha':self.sha,'totalImages':8844,'newImages':1000})
        app=FastAPI();app.include_router(module.router)
        self.client=TestClient(app)

    def write(self,path,value):
        target=self.root/path;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(value),encoding='utf-8')

    def row(self,model='YOLOv8',role='baseline',split='test'):
        return {'model':model,'role':role,'split':split,'cohort':'v4-combined',
                'datasetManifestSha':self.sha,'aggregate':{'map50':.91},
                'assessment':{'rows':[],'summary':{'accepted':False}}}

    def report(self,rows):
        self.write(f'runs/{module.EXPERIMENT}_evaluation/report.json',
                   {'datasetManifestSha':self.sha,'runs':rows})

    def test_missing_evaluation_has_no_invented_metrics(self):
        payload=module.build_expansion_report(self.root)
        self.assertEqual(payload['runs'],[])
        self.assertEqual(payload['evaluation']['completedRows'],0)
        self.assertIsNone(payload['evaluation']['targetMet'])
        self.assertEqual(payload['reports'],[])

    def test_partial_baseline_stays_baseline_no_expanded_fallback(self):
        self.report([self.row()])
        payload=module.build_expansion_report(self.root)
        self.assertEqual(payload['runs'][0]['role'],'baseline')
        self.assertEqual(payload['evaluation']['completedRows'],1)
        self.assertEqual(payload['reports'],[])

    def test_different_manifest_and_duplicate_rows_refused(self):
        row=self.row();row['datasetManifestSha']='b'*64
        self.report([row])
        with self.assertRaises(ValueError):module.build_expansion_report(self.root)
        self.report([self.row(),self.row()])
        with self.assertRaises(ValueError):module.build_expansion_report(self.root)

    def test_failed_audit_and_wrong_cohort_refused(self):
        row=self.row();row['cohort']='original-shwd'
        self.report([row])
        with self.assertRaises(ValueError):module.build_expansion_report(self.root)
        self.report([self.row()])
        self.write('datasets/shwd_construction_v4/audit.json',{'state':'failed','manifestSha':self.sha})
        with self.assertRaises(ValueError):module.build_expansion_report(self.root)

    def test_completed_earlystop_distinct_from_planned_epochs(self):
        name=f'yolov8n_{module.EXPERIMENT}'
        self.write(f'runs/{module.EXPERIMENT}_status.json',{'completedRuns':[name],'state':'completed'})
        self.write(f'runs/{name}/shwd-run.json',{'epochs':30,'stoppedEarly':True})
        (self.root/f'runs/{name}/results.csv').write_text('epoch,loss\n1,0.5\n2,0.4\n')
        row=module.build_expansion_report(self.root)['training'][0]
        self.assertEqual((row['completedEpochs'],row['plannedEpochs'],row['state']),(2,30,'completed'))
        self.assertTrue(row['stoppedEarly'])

    def test_only_completed_eight_rows_expose_allowlisted_downloads(self):
        rows=[self.row(m,r,s) for m in ('YOLOv8','YOLO11') for r in ('baseline','expanded') for s in ('val','test')]
        self.report(rows)
        self.write(f'docs/model-quality/{module.EXPERIMENT}/workflow-status.json',{'state':'completed'})
        self.write(f'runs/{module.EXPERIMENT}_evaluation/status.json',{'state':'completed','targetMet':False})
        target=module.evaluation_folder(self.root)/'metrics.csv';target.write_text('model,value\nYOLOv8,0.91\n')
        with patch.object(module,'ROOT',self.root):
            response=self.client.get('/api/expansion')
            self.assertEqual(response.status_code,200)
            self.assertFalse(response.json()['evaluation']['targetMet'])
            self.assertEqual(response.json()['reports'],[{'label':'CSV','url':'/api/expansion/reports/csv'},
                                                       {'label':'JSON','url':'/api/expansion/reports/json'}])
            self.assertEqual(self.client.get('/api/expansion/reports/csv').status_code,200)
            self.assertEqual(self.client.get('/api/expansion/reports/secret').status_code,404)
            self.assertEqual(self.client.get('/api/expansion/reports/docx').status_code,404)

    def test_invalid_json_returns_error_not_zero_report(self):
        path=module.evaluation_folder(self.root)/'report.json';path.parent.mkdir(parents=True);path.write_text('{')
        with patch.object(module,'ROOT',self.root):
            self.assertEqual(self.client.get('/api/expansion').status_code,503)


if __name__=='__main__':unittest.main()
