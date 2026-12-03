import unittest
from scripts.evaluate_optimization_v5 import select_candidate


def row(ap=.95, precision=.9, recall=.94, f1=.91):
    return dict(model='yolo11n',split='val',imgsz=960,datasetManifestSha='a'*64,
                aggregate={'map50':ap},commonConfidence={'confidence':.25,'macroF1':f1,
                'perClass':{'hat':{'precision':precision},'person':{'recall':recall}}})


class CandidatePolicyTests(unittest.TestCase):
    def test_higher_ap_cannot_hide_safety_regression(self):
        self.assertIsNone(select_candidate(row(),[row(ap=.98,precision=.85)]))
        self.assertIsNone(select_candidate(row(),[row(ap=.98,recall=.90)]))

    def test_no_improvement_is_not_accepted(self):
        self.assertIsNone(select_candidate(row(),[row()]))

    def test_valid_improvement_selected_by_common_f1(self):
        candidates = [row(ap=.97,f1=.92),row(ap=.96,f1=.94)]
        self.assertIs(select_candidate(row(),candidates),candidates[1])

    def test_test_data_forbidden_in_selection(self):
        candidate=row(ap=.98)
        candidate['split']='test'
        with self.assertRaises(ValueError):select_candidate(row(),[candidate])

    def test_mismatched_resolution_rejected(self):
        candidate=row(ap=.98)
        candidate['imgsz']=640
        with self.assertRaises(ValueError):select_candidate(row(),[candidate])

    def test_mismatched_confidence_rejected(self):
        candidate=row(ap=.98)
        candidate['commonConfidence']['confidence']=.9
        with self.assertRaises(ValueError):select_candidate(row(),[candidate])

    def test_nan_is_not_an_improvement(self):
        with self.assertRaises(ValueError):select_candidate(row(),[row(ap=float('nan'))])


if __name__=='__main__':unittest.main()
