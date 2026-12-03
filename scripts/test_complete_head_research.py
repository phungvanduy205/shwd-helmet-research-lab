"""Verify that incomplete or regressed research never advances to final testing."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.complete_head_research import evaluate_gates, run_node_report, wait_for_training


def gate_fixtures():
    base = dict(loc_recall=.9, loc_precision=.92, r_0=.9, r_1=.93, total_false_hardhat=2)
    candidate = dict(base, loc_recall=.92, total_false_hardhat=1)
    val = {'models': {key: {'baseline': {'totals': dict(base)},
        'new_nc1_cascade': {'totals': dict(candidate)}} for key in ('yolov8', 'yolo11')}}
    incident = {'head_detectors_nc1': {key: {'matching': dict(gt_count=5,
        matched_correct_labels=4, false_hardhat_count=0, unmatched_count=0)}
        for key in ('yolov8', 'yolo11')}}
    return val, incident


class CompletionTests(unittest.TestCase):
    def test_both_models_and_both_protocols_are_required(self):
        val, case = gate_fixtures()
        self.assertTrue(evaluate_gates(val, case)[0])
        del val['models']['yolo11']
        self.assertFalse(evaluate_gates(val, case)[0])

    def test_fewer_false_hats_cannot_hide_large_recall_regression(self):
        val, case = gate_fixtures()
        new = val['models']['yolov8']['new_nc1_cascade']['totals']
        new.update(r_1=.8, total_false_hardhat=0)
        self.assertFalse(evaluate_gates(val, case)[0])

    def test_incident_false_hat_or_extra_box_rejects(self):
        val, case = gate_fixtures()
        for field in ('false_hardhat_count', 'unmatched_count'):
            bad = copy.deepcopy(case)
            bad['head_detectors_nc1']['yolo11']['matching'][field] = 1
            self.assertFalse(evaluate_gates(val, bad)[0])

    def test_missing_nan_and_boolean_metrics_are_not_passes(self):
        val, case = gate_fixtures()
        for value in (None, float('nan'), True, 1.2):
            bad = copy.deepcopy(val)
            bad['models']['yolov8']['new_nc1_cascade']['totals']['r_0'] = value
            self.assertFalse(evaluate_gates(bad, case)[0])

    def test_completed_flag_does_not_replace_missing_checkpoints(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            train, output = root / 'train', root / 'output'
            train.mkdir()
            (train / 'progress.json').write_text(json.dumps({'state':'completed'}))
            with patch('scripts.complete_head_research.time.monotonic', side_effect=[0,0,2]), \
                    patch('scripts.complete_head_research.time.sleep'):
                with self.assertRaises(TimeoutError):
                    wait_for_training(train, 1, 1, output)

    def test_bundled_node_package_path_is_resolved_correctly(self):
        with tempfile.TemporaryDirectory() as td:
            runtime = Path(td) / 'node'
            executable = runtime / 'bin/node.exe'
            executable.parent.mkdir(parents=True)
            executable.write_bytes(b'fixture')
            packages = runtime / 'node_modules'
            packages.mkdir()
            with patch('scripts.complete_head_research.run_cmd') as run:
                run_node_report(str(executable), Path(td) / 'log.txt')
            self.assertIn(str(packages), run.call_args.kwargs['env']['NODE_PATH'].split(os.pathsep))


if __name__ == '__main__':
    unittest.main()
