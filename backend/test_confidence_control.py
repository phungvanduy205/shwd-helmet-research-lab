"""User thresholds must filter real detector scores in both serving paths."""
import copy
import io
import os
import unittest
from contextlib import ExitStack
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import app, filter_visible_detections
from backend.head_cascade import associate_with_baseline
from backend.test_app import make_mock_detector


class ConfidenceControlTests(unittest.TestCase):
    def test_invalid_scores_are_hidden_without_mutation(self):
        detections = [{"confidence": v} for v in (.2, .7, float("nan"), None, True, 1.2)]
        before = [d.copy() for d in detections]
        self.assertEqual(filter_visible_detections(detections, .35), [{"confidence": .7}])
        self.assertEqual(detections, before)

    def test_api_paths_obey_selected_threshold_preserve_raw_and_counts(self):
        image = io.BytesIO()
        Image.new("RGB", (160, 100)).save(image, format="PNG")
        proposals = [
            {"classId": 1, "label": "person", "confidence": score,
             "rawConfidence": score, "box": [x, 20, x + 30, 60],
             "classification": {"pHardhat": .1}}
            for x, score in ((10, .2), (70, .75))
        ]
        for model in ("yolov8", "yolo11"):
            for pipeline in ("baseline", "robust"):
                for threshold, expected in ((.05, [ .2, .75]), (.35, [.75]), (.8, [])):
                    with self.subTest(model=model, pipeline=pipeline, confidence=threshold), ExitStack() as stack:
                        stack.enter_context(patch.dict(os.environ, {
                            "SHWD_HELMET_VERIFIER": "off", "SHWD_RIDING_HELMET_GATE": "off"}))
                        detector = make_mock_detector(copy.deepcopy(proposals))
                        stack.enter_context(patch("backend.app.load_model", return_value=detector))
                        stack.enter_context(patch("backend.app.load_robust_resources", return_value=(
                            {"threshold": .53, "encoder_sha256": "mock"}, MagicMock(), MagicMock())))
                        for name in ("_call_propose_heads", "add_mirrored_proposals", "refine_clipped_proposals",
                                     "rescue_small_heads", "classify_proposals", "associate_with_baseline"):
                            stack.enter_context(patch("backend.app." + name, return_value=copy.deepcopy(proposals)))
                        response = TestClient(app).post("/api/predict", params={
                            "model": model, "pipeline": pipeline, "confidence": threshold},
                            files={"file": ("unlabeled.png", image.getvalue(), "image/png")})
                        self.assertEqual(response.status_code, 200, response.text)
                        data = response.json()
                        self.assertEqual([d["confidence"] for d in data["detections"]], expected)
                        self.assertEqual(data["counts"], {"hat": 0, "person": len(expected)})
                        self.assertEqual([d["confidence"] for d in data["rawDetections"]], [.2, .75])
                        # Robust serving keeps the full-frame detector at the
                        # caller's operating threshold; weak discovery is
                        # isolated inside the proposal/rescue scans.
                        self.assertEqual(detector.predict.call_args.kwargs["conf"], threshold)

    def test_small_head_rescue_never_promotes_score_to_threshold(self):
        candidate = {"classId": 0, "rawClassId": 0, "label": "hat", "confidence": .2,
                     "rawConfidence": .2, "box": [50, 30, 70, 50],
                     "classification": {"pHardhat": .95}, "origin": {"method": "highres_corner"}}
        original = copy.deepcopy(candidate)
        low = associate_with_baseline([], [candidate], candidate_confidence=.1,
                                      semantic_threshold=.68, prefer_candidates=True)
        high = associate_with_baseline([], [candidate], candidate_confidence=.8,
                                       semantic_threshold=.68, prefer_candidates=True)
        self.assertEqual([d["confidence"] for d in low], [.2])
        self.assertEqual(high, [])
        self.assertEqual(candidate, original)


if __name__ == "__main__":
    unittest.main()
