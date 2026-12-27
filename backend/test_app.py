"""API contract checks without pretending to have trained SHWD weights."""
import copy
import hashlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import (
    _open_uploaded_image,
    app,
    apply_ambiguous_hat_guard,
    apply_scene_consistency_veto,
    extract_proposals,
    deduplicate_tiled_hats,
    recover_occluded_hats,
    filter_camera_person_heads,
    is_tiled_body_fragment,
    lock,
    preserve_construction_detector_hats,
    suppress_rejected_raw_hat_candidates,
    preserve_verified_baseline_hats,
    project_binary_detections,
    select_robust_imgsz,
    select_internal_rescue_confidence,
    select_refinement_imgsz,
    should_run_small_frame_tta,
    suppress_person_boxes_under_hat,
)


def make_mock_detector(detections_data=None):
    detector = MagicMock()
    result = detector.predict.return_value[0]
    if detections_data is None:
        boxes, classes, confs = [], [], []
    else:
        boxes = [d["box"] for d in detections_data]
        classes = [d["classId"] for d in detections_data]
        confs = [d["confidence"] for d in detections_data]
    result.boxes.xyxy.cpu.return_value.tolist.return_value = boxes
    result.boxes.cls.cpu.return_value.tolist.return_value = classes
    result.boxes.conf.cpu.return_value.tolist.return_value = confs
    return detector


def make_mock_verifier(verify_side_effect=None, verify_return=None, scene_margin=-0.05):
    verifier = MagicMock()
    verifier.verification_info.return_value = {
        "method": "clip",
        "ready": True,
        "threshold": 0.15,
        "minSide": 10,
        "sourceRevision": "mock_rev",
        "weightsSha256": "mock_sha",
    }
    verifier.scene_category_margin.return_value = scene_margin
    if verify_side_effect is not None:
        verifier.verify.side_effect = verify_side_effect
    elif verify_return is not None:
        verifier.verify.return_value = verify_return
    else:
        verifier.verify.side_effect = lambda picture, dets, *args, **kwargs: copy.deepcopy(dets)
    return verifier


class ApiContractTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        image = io.BytesIO()
        Image.new("RGB", (32, 24)).save(image, format="JPEG")
        self.jpeg = image.getvalue()

    def upload(self, image=None, query="model=yolov8&confidence=0.35"):
        return self.client.post(f"/api/predict?{query}", files={"file": ("frame.jpg", self.jpeg if image is None else image, "image/jpeg")})

    def test_resolution_selector_uses_high_resolution_only_for_wide_frames(self):
        self.assertEqual(select_robust_imgsz(600, 601), 960)
        self.assertEqual(select_robust_imgsz(524, 381), 1088)
        self.assertEqual(select_robust_imgsz(1536, 730), 1280)
        self.assertEqual(select_robust_imgsz(1280, 640), 1280)
        with self.assertRaises(ValueError):
            select_robust_imgsz(0, 640)

    def test_suppresses_person_duplicate_directly_below_hat(self):
        detections = [
            {"classId": 0, "label": "hat", "confidence": 0.56, "box": [118, 86, 128, 98]},
            {"classId": 1, "label": "person", "confidence": 0.36, "box": [117, 100, 130, 119]},
            {"classId": 1, "label": "person", "confidence": 0.52, "box": [238, 129, 251, 144]},
        ]
        result = suppress_person_boxes_under_hat(detections)
        self.assertEqual(len(result), 2)
        self.assertEqual([item["classId"] for item in result], [0, 1])

    def test_tiled_body_fragment_needs_missing_context_and_verified_hat(self):
        hat = {"box": [100, 50, 124, 78], "classId": 0, "confidence": .8,
               "verification": {"status": "verified"}}
        person = {"box": [98, 107, 112, 122], "classId": 1, "confidence": .58,
                  "origin": {"region": [0, 85, 116, 250], "minViewTop": 85}, "headPresence": {"margin": .02}}
        def check(candidate, anchor=hat):
            return is_tiled_body_fragment(candidate, [anchor, candidate])
        self.assertTrue(check(person))
        self.assertFalse(check(dict(person, origin={**person["origin"], "minViewTop": 20})))
        self.assertFalse(check(dict(person, headPresence={"margin": .12})))
        self.assertFalse(check(dict(person, origin={"region": [0, 0, 400, 250]})))
        self.assertFalse(check(person, dict(hat, verification={"status": "uncertain"})))
        self.assertFalse(check(person, dict(hat, box=[150, 50, 174, 78])))
        self.assertFalse(check(hat))

    def test_internal_rescue_confidence_defaults_to_normal_proposal_floor(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SHWD_INTERNAL_RESCUE_CONFIDENCE", None)
            self.assertEqual(select_internal_rescue_confidence(0.05), 0.05)

    def test_internal_rescue_confidence_is_bounded_and_opt_in(self):
        with patch.dict(os.environ, {"SHWD_INTERNAL_RESCUE_CONFIDENCE": "0.02"}):
            self.assertEqual(select_internal_rescue_confidence(0.05), 0.02)
        for raw in ("0", "0.009", "0.06", "nan", "not-a-number"):
            with patch.dict(os.environ, {"SHWD_INTERNAL_RESCUE_CONFIDENCE": raw}):
                self.assertEqual(select_internal_rescue_confidence(0.05), 0.05)

    def test_ambiguous_hat_guard_downgrades_only_weak_verified_hat(self):
        detections = [
            {
                "classId": 0,
                "label": "hat",
                "rawClassId": 0,
                "rawConfidence": 0.55,
                "confidence": 0.55,
                "classification": {"pHardhat": 0.62},
                "verification": {"status": "verified", "margin": 0.004},
            },
            {
                "classId": 0,
                "label": "hat",
                "rawClassId": 0,
                "rawConfidence": 0.72,
                "confidence": 0.72,
                "classification": {"pHardhat": 0.62},
                "verification": {"status": "verified", "margin": 0.004},
            },
            {
                "classId": 0,
                "label": "hat",
                "rawClassId": 0,
                "rawConfidence": 0.55,
                "confidence": 0.55,
                "classification": {"pHardhat": 0.92},
                "verification": {"status": "verified", "margin": 0.004},
            },
        ]
        result, count = apply_ambiguous_hat_guard(detections)
        self.assertEqual(count, 1)
        self.assertEqual(result[0]["classId"], 1)
        self.assertEqual(result[0]["label"], "person")
        self.assertEqual(result[0]["verification"]["reason"], "low_confidence_helmet_ambiguity")
        self.assertEqual(result[1]["classId"], 0)
        self.assertEqual(result[2]["classId"], 0)
        self.assertEqual(detections[0]["classId"], 0)

    def test_small_frame_tta_is_limited_to_low_resolution_inputs(self):
        self.assertTrue(should_run_small_frame_tta(500, 334))
        self.assertFalse(should_run_small_frame_tta(1280, 720))
        with self.assertRaises(ValueError):
            should_run_small_frame_tta(0, 334)

    def test_refinement_size_is_bounded_and_opt_in(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SHWD_REFINEMENT_IMGSZ", None)
            self.assertEqual(select_refinement_imgsz(960), 640)
        with patch.dict(os.environ, {"SHWD_REFINEMENT_IMGSZ": "960"}, clear=False):
            self.assertEqual(select_refinement_imgsz(960), 960)
        with patch.dict(os.environ, {"SHWD_REFINEMENT_IMGSZ": "2048"}, clear=False):
            self.assertEqual(select_refinement_imgsz(960), 640)

    def test_scene_consistency_veto_rejects_observed_weak_candidate(self):
        detections = [{
            "classId": 0,
            "label": "hat",
            "confidence": 0.79,
            "box": [20.0, 10.0, 80.0, 70.0],
            "verification": {
                "status": "verified",
                "margin": 0.02,
                "categoryMargins": {"motorcycle_helmet": 0.02364},
            },
        }]
        original = copy.deepcopy(detections)
        result, count = apply_scene_consistency_veto(detections, scene_margin=-0.0145)
        self.assertEqual(count, 1)
        self.assertEqual(result[0]["classId"], 2)
        self.assertEqual(result[0]["label"], "uncertain")
        self.assertEqual(result[0]["rawClassId"], 0)
        self.assertEqual(result[0]["verification"]["reason"], "scene_inconsistent_weak_motorcycle_margin")
        self.assertEqual(detections, original)

    def test_scene_consistency_veto_preserves_strong_candidate(self):
        detections = [{
            "classId": 0,
            "label": "hat",
            "confidence": 0.90,
            "box": [20.0, 10.0, 80.0, 70.0],
            "verification": {"status": "verified", "categoryMargins": {"motorcycle_helmet": 0.031}},
        }]
        result, count = apply_scene_consistency_veto(detections, scene_margin=-0.01)
        self.assertEqual(count, 0)
        self.assertEqual(result, detections)

    def test_scene_consistency_veto_preserves_positive_scene(self):
        detections = [{
            "classId": 0,
            "label": "hat",
            "confidence": 0.90,
            "box": [20.0, 10.0, 80.0, 70.0],
            "verification": {"status": "verified", "categoryMargins": {"motorcycle_helmet": 0.01}},
        }]
        result, count = apply_scene_consistency_veto(detections, scene_margin=0.02)
        self.assertEqual(count, 0)
        self.assertEqual(result, detections)

    def test_missing_weights_report_unready_without_predictions(self):
        with patch("backend.app.load_model", side_effect=ValueError("Missing SHWD weights")):
            self.assertFalse(self.client.get("/api/health").json()["models"]["yolov8"]["ready"])
            response = self.upload()
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("detections", response.json())

    def test_reject_invalid_query_and_image(self):
        for query in ("model=coco", "model=yolov8&confidence=nan", "model=yolov8&confidence=2"):
            self.assertEqual(self.upload(query=query).status_code, 422)
        self.assertEqual(self.upload(b"not an image").status_code, 400)
        self.assertEqual(self.client.post("/api/predict?model=yolo11", files={"wrong": ("x", b"x")}).status_code, 400)

    def test_invalid_and_valid_images_with_monkeypatched_global_image_open(self):
        self.assertTrue(callable(_open_uploaded_image))
        detector = make_mock_detector([])
        verifier = make_mock_verifier(verify_return=[])
        with patch("PIL.Image.open", side_effect=ModuleNotFoundError("No module named 'pi_heif'")), \
             patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_verifier", return_value=verifier):
            self.assertEqual(self.upload(b"not an image").status_code, 400)
            response = self.upload()
            self.assertEqual(response.status_code, 200)
        with Image.open(io.BytesIO(self.jpeg)) as restored:
            self.assertIsNotNone(restored)

    def test_upload_size_bound(self):
        self.assertEqual(self.upload(b"x" * (5 * 1024 * 1024 + 1)).status_code, 413)

    def test_busy_predict_retries_instead_of_unbounded_queue(self):
        lock.acquire()
        try:
            self.assertEqual(self.upload().status_code, 429)
        finally:
            lock.release()

    def test_camera_person_gate_drops_non_head_regions_but_keeps_head_evidence(self):
        picture = Image.new("RGB", (320, 240))
        head = {
            "classId": 1,
            "label": "person",
            "confidence": 0.82,
            "box": [20.0, 20.0, 80.0, 80.0],
        }
        vest = {
            "classId": 1,
            "label": "person",
            "confidence": 0.71,
            "box": [140.0, 60.0, 300.0, 230.0],
        }
        hat = {
            "classId": 0,
            "label": "hat",
            "confidence": 0.88,
            "box": [220.0, 10.0, 260.0, 50.0],
        }
        verifier = MagicMock()
        verifier._model = object()
        verifier._preprocess = lambda image: image
        verifier._device = "cpu"
        accepted_head = copy.deepcopy(head)
        accepted_head["headPresence"] = {"margin": 0.12}
        with patch(
            "backend.head_presence.filter_head_regions",
            return_value=([accepted_head], [copy.deepcopy(vest)]),
        ):
            filtered, removed = filter_camera_person_heads(
                [head, vest, hat], picture, verifier
            )
        self.assertEqual(removed, 1)
        self.assertEqual(filtered, [accepted_head, hat])

    def test_camera_fast_applies_person_head_gate_before_response(self):
        detector = make_mock_detector([
            {"box": [8.0, 8.0, 28.0, 28.0], "classId": 1, "confidence": 0.82},
        ])
        verifier = make_mock_verifier(verify_return=[])
        verifier._model = object()
        verifier._preprocess = lambda image: image
        verifier._device = "cpu"
        with patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_verifier", return_value=verifier), \
             patch("backend.head_presence.filter_head_regions", return_value=([], [
                 {"box": [8.0, 8.0, 28.0, 28.0], "classId": 1, "label": "person", "confidence": 0.82}
             ])):
            response = self.upload(query="model=yolov8&confidence=0.30&pipeline=camera_fast")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["detections"], [])
        self.assertEqual(data["counts"], {"hat": 0, "person": 0})
        self.assertEqual(data["cameraParameters"]["personHeadFilteredCount"], 1)

    def test_explicit_cpu_inference_does_not_select_training_gpu(self):
        detector = MagicMock()
        result = detector.predict.return_value[0]
        for name in ("xyxy", "cls", "conf"):
            getattr(result.boxes, name).cpu.return_value.tolist.return_value = []
        mock_verifier = make_mock_verifier(verify_return=[])
        with patch.dict(os.environ, {"SHWD_INFERENCE_DEVICE": "cpu"}), \
             patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_verifier", return_value=mock_verifier):
            self.assertEqual(self.upload().status_code, 200)
            self.assertEqual(detector.predict.call_args.kwargs["device"], "cpu")
            self.assertEqual(self.client.get("/api/health").json()["models"]["yolov8"]["device"], "cpu")

    def test_class0_rejected_projected_to_person_rejected_and_raw_detections_unchanged(self):
        detector = make_mock_detector([{"box": [10.0, 10.0, 30.0, 20.0], "classId": 0, "confidence": 0.88}])
        verifier = make_mock_verifier()

        def mock_verify(picture, dets):
            rejected = copy.deepcopy(dets[0])
            rejected["classId"] = 2
            rejected["label"] = "uncertain"
            rejected["rawClassId"] = 0
            rejected["verification"] = {
                "status": "uncertain",
                "reason": "non_helmet_or_ambiguous",
                "margin": -0.05,
                "positiveCosine": 0.20,
                "negativeCosine": 0.25,
                "method": "clip",
                "threshold": 0.15,
            }
            return [rejected]

        verifier.verify.side_effect = mock_verify
        with patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_verifier", return_value=verifier):
            response = self.upload()
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(len(data["detections"]), 1)
            det = data["detections"][0]
            self.assertEqual(det["classId"], 1)
            self.assertEqual(det["label"], "person")
            self.assertEqual(det["rawClassId"], 0)
            self.assertEqual(det["confidence"], 0.88)
            self.assertEqual(det["box"], [10.0, 10.0, 30.0, 20.0])
            self.assertEqual(det["verification"]["status"], "rejected")
            self.assertEqual(det["verification"]["reason"], "non_helmet_or_ambiguous")
            self.assertEqual(det["verification"]["margin"], -0.05)

            self.assertEqual(len(data["rawDetections"]), 1)
            raw = data["rawDetections"][0]
            self.assertEqual(raw["classId"], 0)
            self.assertEqual(raw["label"], "hat")
            self.assertEqual(raw["confidence"], 0.88)
            self.assertEqual(raw["box"], [10.0, 10.0, 30.0, 20.0])
            self.assertNotIn("verification", raw)

            self.assertEqual(data["counts"], {"hat": 0, "person": 1})
            self.assertNotIn("uncertain", data["counts"])
            self.assertTrue(data["verification"]["required"])
            self.assertEqual(data["verification"]["method"], "clip")

    def test_required_missing_verifier_returns_503(self):
        detector = make_mock_detector([{"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.88}])
        system_path = r"D:\PrivatePath\SecretFolder\config.json"
        with patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_verifier", side_effect=OSError(f"Verifier config file not found: {system_path}")):
            response = self.upload()
            self.assertEqual(response.status_code, 503)
            detail = response.json().get("detail", "")
            self.assertNotIn("PrivatePath", detail)
            self.assertNotIn("SecretFolder", detail)
            self.assertNotIn(system_path, detail)
            self.assertIn("config.json", detail)
            self.assertNotIn("detections", response.json())

    def test_encode_failure_returns_503_fail_closed(self):
        detector = make_mock_detector([{"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.88}])
        verifier = make_mock_verifier(
            verify_side_effect=RuntimeError("CLIP image encoding failed: device error at D:\\secret\\clip.py\nTraceback...")
        )
        with patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_verifier", return_value=verifier):
            response = self.upload()
            self.assertEqual(response.status_code, 503)
            detail = response.json().get("detail", "")
            self.assertNotIn("secret", detail)
            self.assertNotIn("Traceback", detail)
            self.assertNotIn("detections", response.json())

    def test_health_unready_separate(self):
        verifier_err = OSError(r"CLIP weights file not found: D:\internal\models\clip.pt")
        with patch("backend.app.load_model", return_value=MagicMock()), \
             patch("backend.app.load_verifier", side_effect=verifier_err):
            health = self.client.get("/api/health").json()
            self.assertTrue(health["models"]["yolov8"]["ready"])
            self.assertFalse(health["verification"]["ready"])
            self.assertTrue(health["verification"]["required"])
            self.assertEqual(health["verification"]["method"], "clip")
            self.assertNotIn("internal", health["verification"].get("detail", ""))

        verifier = make_mock_verifier()
        with patch("backend.app.load_model", side_effect=ValueError("Chua co best.pt")), \
             patch("backend.app.load_verifier", return_value=verifier):
            health = self.client.get("/api/health").json()
            self.assertFalse(health["models"]["yolov8"]["ready"])
            self.assertTrue(health["verification"]["ready"])
            self.assertTrue(health["verification"]["required"])
            self.assertEqual(health["verification"]["method"], "clip")

    def test_off_mode_explicitly_labeled(self):
        detector = make_mock_detector([{"box": [10.0, 10.0, 25.0, 20.0], "classId": 0, "confidence": 0.9}])
        with patch.dict(os.environ, {"SHWD_HELMET_VERIFIER": "off"}), \
             patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_verifier") as mock_load_verifier:
            health = self.client.get("/api/health").json()
            self.assertEqual(health["verification"]["method"], "none")
            self.assertFalse(health["verification"]["required"])
            self.assertFalse(health["verification"]["ready"])

            response = self.upload()
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["verification"], {"method": "none", "required": False, "ready": False})
            self.assertEqual(data["counts"], {"hat": 1, "person": 0})
            self.assertNotIn("uncertain", data["counts"])
            self.assertEqual(len(data["rawDetections"]), 1)
            self.assertEqual(data["rawDetections"][0]["classId"], 0)
            self.assertEqual(data["detections"][0]["classId"], 0)
            self.assertEqual(data["detections"][0]["label"], "hat")
            mock_load_verifier.assert_not_called()

    def test_counts_verified_mixed(self):
        detector = make_mock_detector([
            {"box": [2.0, 2.0, 12.0, 12.0], "classId": 0, "confidence": 0.95},
            {"box": [14.0, 2.0, 24.0, 12.0], "classId": 0, "confidence": 0.70},
            {"box": [5.0, 14.0, 20.0, 22.0], "classId": 1, "confidence": 0.85},
        ])
        verifier = make_mock_verifier()

        def mock_verify_mixed(picture, dets):
            verified_dets = []
            d0 = copy.deepcopy(dets[0])
            d0["verification"] = {"status": "verified", "margin": 0.25, "method": "clip"}
            verified_dets.append(d0)

            d1 = copy.deepcopy(dets[1])
            d1["classId"] = 2
            d1["label"] = "uncertain"
            d1["rawClassId"] = 0
            d1["verification"] = {"status": "uncertain", "reason": "non_helmet_or_ambiguous", "margin": -0.1, "method": "clip"}
            verified_dets.append(d1)

            d2 = copy.deepcopy(dets[2])
            verified_dets.append(d2)
            return verified_dets

        verifier.verify.side_effect = mock_verify_mixed
        with patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_verifier", return_value=verifier):
            response = self.upload()
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertEqual(data["counts"], {"hat": 1, "person": 2})
            self.assertNotIn("uncertain", data["counts"])
            self.assertEqual(len(data["rawDetections"]), 3)
            self.assertEqual([d["classId"] for d in data["rawDetections"]], [0, 0, 1])
            self.assertEqual([d["classId"] for d in data["detections"]], [0, 1, 1])
            self.assertEqual([d["label"] for d in data["detections"]], ["hat", "person", "person"])
            self.assertEqual(data["detections"][1]["rawClassId"], 0)
            self.assertEqual(data["detections"][1]["verification"]["status"], "rejected")
            self.assertTrue(data["verification"]["required"])

    def test_nested_helmet_is_not_a_second_worker(self):
        hat = {"classId": 0, "box": [20, 20, 90, 100], "confidence": .8}
        fragment = dict(hat, box=[22, 25, 66, 75], confidence=.55)
        neighbor = dict(hat, box=[80, 20, 140, 85], confidence=.6)
        self.assertEqual(deduplicate_tiled_hats([fragment, neighbor, hat]), [hat, neighbor])

    def test_occluded_hat_needs_two_views_and_original_verification(self):
        image = Image.new("RGB", (500, 360))
        existing = [{"classId": 0, "box": [20, 20, 80, 90], "confidence": .8}]
        model, verifier = MagicMock(), MagicMock()
        first, second = MagicMock(), MagicMock()
        model.predict.return_value = [first, second]
        first.boxes.data.cpu.return_value.tolist.return_value = [[350, 80, 410, 145, .46, 0]]
        second.boxes.data.cpu.return_value.tolist.return_value = []
        def recover(conf=.35):
            return recover_occluded_hats(image, existing, model, verifier, {"conf": conf})
        self.assertEqual(recover(), [])
        second.boxes.data.cpu.return_value.tolist.return_value = [[353, 82, 411, 143, .15, 0]]
        self.assertEqual(recover(.5), [])
        verifier.verify.assert_not_called()
        verifier.verify.side_effect = lambda source, dets: [dict(dets[0], verification={"margin": .02})]
        self.assertEqual(recover()[0]["confidence"], .46)
        self.assertIs(verifier.verify.call_args.args[0], image)
        verifier.verify.side_effect = lambda source, dets: [dict(dets[0], classId=2)]
        self.assertEqual(recover(), [])

    def test_tiled_image_omits_unverified_without_counting_as_person(self):
        image = io.BytesIO()
        Image.new("RGB", (551, 362)).save(image, format="JPEG")
        detector = make_mock_detector([
            {"box": [30, 30, 39, 39], "classId": 0, "confidence": 0.7},
            {"box": [80, 80, 100, 100], "classId": 1, "confidence": 0.8},
        ])
        full = detector.predict.return_value[0]
        empty = make_mock_detector().predict.return_value[0]
        detector.predict.side_effect = [[full] + [empty] * 4, [empty] * 5]
        verifier = make_mock_verifier()
        verifier._model = None
        def classify(picture, dets):
            return [dict(d, classId=2, label="uncertain") if d["classId"] == 0 else d for d in dets]
        verifier.verify_small_heads.side_effect = classify
        with patch("backend.app.load_model", return_value=detector), patch(
            "backend.app.load_verifier", return_value=verifier
        ):
            response = self.upload(image.getvalue(), "model=yolov8&pipeline=camera_fast&tiling=true")
        self.assertEqual(response.status_code, 200, response.text)
        data = response.json()
        self.assertEqual(data["cameraParameters"]["regionCount"], 10)
        self.assertEqual(data["counts"], {"hat": 0, "person": 1})
        self.assertEqual([d["classId"] for d in data["detections"]], [1])
        self.assertEqual(data["rawDetections"][1]["origin"]["region"], [0, 0, 551, 362])

    def test_project_binary_detections_pure_helper(self):
        # 1. No input mutation / deepcopy check
        original = [
            {"classId": 2, "label": "uncertain", "rawClassId": 0, "confidence": 0.8,
             "box": [5.0, 5.0, 15.0, 15.0], "verification": {"status": "uncertain", "reason": "small_region"}}
        ]
        snapshot = copy.deepcopy(original)
        projected = project_binary_detections(original, 100, 100)
        self.assertEqual(original, snapshot)
        self.assertIsNot(projected[0], original[0])

        # 2. Verified hat (0) and original person (1) preserved
        clean_inputs = [
            {"classId": 0, "label": "hat", "confidence": 0.95, "box": [2.0, 2.0, 20.0, 20.0], "verification": {"status": "verified"}},
            {"classId": 1, "label": "person", "confidence": 0.85, "box": [25.0, 2.0, 40.0, 20.0]},
        ]
        out_clean = project_binary_detections(clean_inputs, 100, 100)
        self.assertEqual(len(out_clean), 2)
        self.assertEqual(out_clean[0]["classId"], 0)
        self.assertEqual(out_clean[0]["label"], "hat")
        self.assertEqual(out_clean[0]["verification"]["status"], "verified")
        self.assertEqual(out_clean[1]["classId"], 1)
        self.assertEqual(out_clean[1]["label"], "person")

        # 3. Uncertain (2) with small valid region mapped to person (1), status rejected
        uncertain_small = [
            {"classId": 2, "label": "uncertain", "rawClassId": 0, "confidence": 0.77,
             "box": [2.0, 2.0, 8.0, 8.0],
             "verification": {"status": "uncertain", "reason": "small_region", "margin": None, "threshold": 0.15}}
        ]
        out_small = project_binary_detections(uncertain_small, 100, 100)
        detailed = project_binary_detections(uncertain_small, 100, 100, omit_uncertain=True)
        self.assertEqual(detailed, [])
        self.assertEqual(len(out_small), 1)
        self.assertEqual(out_small[0]["classId"], 1)
        self.assertEqual(out_small[0]["label"], "person")
        self.assertEqual(out_small[0]["rawClassId"], 0)
        self.assertEqual(out_small[0]["confidence"], 0.77)
        self.assertEqual(out_small[0]["box"], [2.0, 2.0, 8.0, 8.0])
        self.assertEqual(out_small[0]["verification"]["status"], "rejected")
        self.assertEqual(out_small[0]["verification"]["reason"], "small_region")
        self.assertIsNone(out_small[0]["verification"]["margin"])

        # 4. reason='invalid_box' candidates omitted
        invalid_reason = [
            {"classId": 2, "label": "uncertain", "box": [5.0, 5.0, 15.0, 15.0],
             "verification": {"status": "uncertain", "reason": "invalid_box"}},
            {"classId": 0, "label": "hat", "box": [5.0, 5.0, 15.0, 15.0], "reason": "invalid_box"},
        ]
        self.assertEqual(project_binary_detections(invalid_reason, 100, 100), [])

        # 5. Non-finite, reversed, empty, and outside boxes skipped
        bad_geometries = [
            {"classId": 0, "box": [float("nan"), 0.0, 10.0, 10.0]},
            {"classId": 1, "box": [0.0, float("inf"), 10.0, 10.0]},
            {"classId": 0, "box": [20.0, 20.0, 10.0, 10.0]},  # reversed x & y
            {"classId": 1, "box": [10.0, 5.0, 5.0, 15.0]},   # reversed x
            {"classId": 0, "box": [5.0, 5.0, 5.0, 10.0]},    # empty width
            {"classId": 1, "box": [5.0, 5.0, 10.0, 5.0]},    # empty height
            {"classId": 0, "box": [120.0, 120.0, 150.0, 150.0]},  # completely outside (100, 100)
            {"classId": 1, "box": [-40.0, -40.0, -10.0, -10.0]},  # completely negative outside
            {"classId": 0, "box": "not a list"},             # malformed
            {"classId": 1, "box": [1.0, 2.0]},                # short length
        ]
        self.assertEqual(project_binary_detections(bad_geometries, 100, 100), [])

        # 6. Unrecognized class fails closed with ValueError
        with self.assertRaises(ValueError):
            project_binary_detections([{"classId": 3, "box": [1.0, 1.0, 10.0, 10.0]}], 100, 100)
        with self.assertRaises(ValueError):
            project_binary_detections([{"classId": -1, "box": [1.0, 1.0, 10.0, 10.0]}], 100, 100)

    def test_unrecognized_verifier_class_fails_closed_http503(self):
        detector = make_mock_detector([{"box": [2.0, 2.0, 10.0, 10.0], "classId": 0, "confidence": 0.9}])
        verifier = make_mock_verifier()

        def mock_verify_invalid_class(picture, dets):
            d = copy.deepcopy(dets[0])
            d["classId"] = 99  # Unrecognized class
            return [d]

        verifier.verify.side_effect = mock_verify_invalid_class
        with patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_verifier", return_value=verifier):
            response = self.upload()
            self.assertEqual(response.status_code, 503)
            self.assertIn("Unrecognized classId", response.json().get("detail", ""))

    def test_api_filters_invalid_boxes_preserving_raw(self):
        detector = make_mock_detector([
            {"box": [2.0, 2.0, 10.0, 10.0], "classId": 0, "confidence": 0.9},
            {"box": [20.0, 20.0, 5.0, 5.0], "classId": 1, "confidence": 0.8},   # reversed
            {"box": [100.0, 100.0, 200.0, 200.0], "classId": 0, "confidence": 0.7},  # outside 32x24
        ])
        verifier = make_mock_verifier()

        def mock_verify_with_invalid(picture, dets):
            res = []
            d0 = copy.deepcopy(dets[0])
            d0["verification"] = {"status": "uncertain", "reason": "invalid_box"}
            res.append(d0)
            res.append(copy.deepcopy(dets[1]))
            res.append(copy.deepcopy(dets[2]))
            return res

        verifier.verify.side_effect = mock_verify_with_invalid
        with patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_verifier", return_value=verifier):
            response = self.upload()
            self.assertEqual(response.status_code, 200)
            data = response.json()
            # All 3 were skipped by projection (1: reason=invalid_box, 2: reversed, 3: outside)
            self.assertEqual(data["detections"], [])
            self.assertEqual(data["counts"], {"hat": 0, "person": 0})
            # But raw detections remain exactly as detector returned (3 items)
            self.assertEqual(len(data["rawDetections"]), 3)

    def test_inference_threads_configuration(self):
        with patch.dict(os.environ, {"SHWD_INFERENCE_THREADS": "2"}), \
             patch("torch.set_num_threads") as mock_set_num_threads:
            from backend.app import configure_inference_threads
            configure_inference_threads()
            mock_set_num_threads.assert_called_with(2)

    def test_experiments_read_actual_workflow_without_requiring_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runs = root / "runs"
            (runs / "example").mkdir(parents=True)
            (runs / "workflow.json").write_text(json.dumps({"state": "running", "runs": ["example"]}))
            (runs / "example/status.json").write_text(json.dumps({"epoch": 4, "epochs": 100}))
            with patch("backend.app.ROOT", root):
                response = self.client.get("/api/experiments")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["runs"], [])
                self.assertEqual(response.json()["progress"][0]["epoch"], 4)

    def test_artifacts_exclude_weights_and_directory_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            run = root / "runs/example"
            run.mkdir(parents=True)
            (run / "results.csv").write_text("epoch,loss\n1,0.5")
            (run / "best.pt").write_bytes(b"not served")
            (root / "private.json").write_text("{}")
            with patch("backend.app.ROOT", root):
                self.assertEqual(self.client.get("/api/artifacts/example/results.csv").status_code, 200)
                self.assertEqual(self.client.get("/api/artifacts/example/best.pt").status_code, 404)
                self.assertEqual(self.client.get("/api/artifacts/example/%2e%2e/%2e%2e/private.json").status_code, 404)

    def test_active_registry_valid_selection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights_dir = root / "runs/yolov8n_occlusion_20261021_cpu/weights"
            weights_dir.mkdir(parents=True)
            weights_file = weights_dir / "best.pt"
            weights_file.write_bytes(b"mock_weights_data")
            expected_sha = hashlib.sha256(b"mock_weights_data").hexdigest()

            manifest_file = weights_dir / "best.json"
            manifest_file.write_text(json.dumps({
                "dataset": "SHWD",
                "model": "yolov8",
                "classes": ["hat", "person"],
                "sha256": expected_sha,
            }), encoding="utf-8")

            registry_dir = root / "backend/models"
            registry_dir.mkdir(parents=True)

            from backend.app import weight_path, load_model, cache

            with patch("backend.app.ROOT", root), \
                 patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SHWD_YOLOV8_WEIGHTS", None)
                os.environ.pop("SHWD_YOLO11_WEIGHTS", None)

                # 1. No active.json: retains default
                self.assertEqual(weight_path("yolov8"), root / "backend/models/yolov8/best.pt")

                # 2. Write active.json selecting yolov8
                active_file = registry_dir / "active.json"
                active_file.write_text(json.dumps({
                    "version": 1,
                    "models": {
                        "yolov8": {
                            "weights": "runs/yolov8n_occlusion_20261021_cpu/weights/best.pt",
                            "sha256": expected_sha,
                        }
                    }
                }), encoding="utf-8")

                # Key yolov8 returns selected weights bounded inside ROOT
                self.assertEqual(weight_path("yolov8"), weights_file.resolve())

                # Key absent (yolo11) retains existing default
                self.assertEqual(weight_path("yolo11"), root / "backend/models/yolo11/best.pt")

                # load_model loads the selected model and caches it
                mock_model = MagicMock()
                mock_model.names = {0: "hat", 1: "person"}
                mock_model.task = "detect"
                old_cache = dict(cache)
                try:
                    cache.clear()
                    with patch("ultralytics.YOLO", return_value=mock_model) as mock_yolo:
                        loaded = load_model("yolov8")
                        self.assertIs(loaded, mock_model)
                        mock_yolo.assert_called_once_with(str(weights_file.resolve()), task="detect")

                        # Second load hits cache without invoking YOLO again
                        loaded2 = load_model("yolov8")
                        self.assertIs(loaded2, mock_model)
                        self.assertEqual(mock_yolo.call_count, 1)
                finally:
                    cache.clear()
                    cache.update(old_cache)

    def test_active_registry_env_precedence(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights_dir = root / "runs/yolov8n_occlusion_20261021_cpu/weights"
            weights_dir.mkdir(parents=True)
            run_weights = weights_dir / "best.pt"
            run_weights.write_bytes(b"run_weights")
            run_sha = hashlib.sha256(b"run_weights").hexdigest()

            registry_dir = root / "backend/models"
            registry_dir.mkdir(parents=True)
            (registry_dir / "active.json").write_text(json.dumps({
                "version": 1,
                "models": {
                    "yolov8": {
                        "weights": "runs/yolov8n_occlusion_20261021_cpu/weights/best.pt",
                        "sha256": run_sha,
                    }
                }
            }), encoding="utf-8")

            custom_weights = root / "custom/custom_best.pt"
            from backend.app import weight_path

            # Explicit env overrides active.json
            with patch("backend.app.ROOT", root), \
                 patch.dict(os.environ, {"SHWD_YOLOV8_WEIGHTS": str(custom_weights)}):
                self.assertEqual(weight_path("yolov8"), custom_weights)

            # Even if active.json is malformed, explicit env still takes precedence
            (registry_dir / "active.json").write_text("{malformed: json", encoding="utf-8")
            with patch("backend.app.ROOT", root), \
                 patch.dict(os.environ, {"SHWD_YOLOV8_WEIGHTS": str(custom_weights)}):
                self.assertEqual(weight_path("yolov8"), custom_weights)

    def test_active_registry_directory_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            registry_dir = root / "backend/models"
            registry_dir.mkdir(parents=True)
            active_file = registry_dir / "active.json"
            from backend.app import weight_path

            # Directory traversal outside ROOT via ..
            active_file.write_text(json.dumps({
                "version": 1,
                "models": {
                    "yolov8": {
                        "weights": "../../secret.pt",
                        "sha256": "425004355d5d0f62d3ed0e00e2a9c4d5440d97bbd206f4f3e923d819bbbccb13",
                    }
                }
            }), encoding="utf-8")

            with patch("backend.app.ROOT", root), \
                 patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SHWD_YOLOV8_WEIGHTS", None)
                with self.assertRaises(ValueError) as ctx:
                    weight_path("yolov8")
                self.assertIn("traverses outside ROOT", str(ctx.exception))

            # Absolute path rejected
            abs_path = "/etc/passwd" if os.name != "nt" else "C:\\secret.pt"
            active_file.write_text(json.dumps({
                "version": 1,
                "models": {
                    "yolov8": {
                        "weights": abs_path,
                        "sha256": "425004355d5d0f62d3ed0e00e2a9c4d5440d97bbd206f4f3e923d819bbbccb13",
                    }
                }
            }), encoding="utf-8")

            with patch("backend.app.ROOT", root), \
                 patch.dict(os.environ, {}, clear=False):
                os.environ.pop("SHWD_YOLOV8_WEIGHTS", None)
                with self.assertRaises(ValueError) as ctx:
                    weight_path("yolov8")
                self.assertIn("relative path", str(ctx.exception))

    def test_active_registry_malformed_raises_not_silently_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            registry_dir = root / "backend/models"
            registry_dir.mkdir(parents=True)
            active_file = registry_dir / "active.json"
            from backend.app import weight_path

            bad_cases = [
                "not json at all",
                json.dumps([]),
                json.dumps("string root"),
                json.dumps({"version": 2, "models": {}}),
                json.dumps({"version": "1", "models": {}}),
                json.dumps({"version": True, "models": {}}),
                json.dumps({"models": {}}),
                json.dumps({"version": 1, "models": []}),
                json.dumps({"version": 1, "models": "bad_models"}),
                json.dumps({"version": 1, "models": {"yolov8": "not a dict"}}),
                json.dumps({"version": 1, "models": {"yolov8": {"weights": "", "sha256": "a" * 64}}}),
                json.dumps({"version": 1, "models": {"yolov8": {"weights": "valid/path.pt", "sha256": "short"}}}),
                json.dumps({"version": 1, "models": {"yolov8": {"weights": "valid/path.pt", "sha256": "g" * 64}}}),
                json.dumps({"version": 1, "models": {"yolov8": {"weights": "valid/path.pt", "sha256": 12345}}}),
            ]

            for case in bad_cases:
                active_file.write_text(case, encoding="utf-8")
                with patch("backend.app.ROOT", root), \
                     patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("SHWD_YOLOV8_WEIGHTS", None)
                    with self.assertRaises(ValueError, msg=f"Should raise for case: {case}"):
                        weight_path("yolov8")

    def test_active_registry_hash_mismatch_precache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            weights_dir = root / "runs/yolov8n_occlusion_20261021_cpu/weights"
            weights_dir.mkdir(parents=True)
            weights_file = weights_dir / "best.pt"
            weights_file.write_bytes(b"model_weights_data")
            correct_sha = hashlib.sha256(b"model_weights_data").hexdigest()

            manifest_file = weights_dir / "best.json"
            manifest_file.write_text(json.dumps({
                "dataset": "SHWD",
                "model": "yolov8",
                "classes": ["hat", "person"],
                "sha256": correct_sha,
            }), encoding="utf-8")

            registry_dir = root / "backend/models"
            registry_dir.mkdir(parents=True)
            active_file = registry_dir / "active.json"
            active_file.write_text(json.dumps({
                "version": 1,
                "models": {
                    "yolov8": {
                        "weights": "runs/yolov8n_occlusion_20261021_cpu/weights/best.pt",
                        "sha256": correct_sha,
                    }
                }
            }), encoding="utf-8")

            mock_model = MagicMock()
            mock_model.names = {0: "hat", 1: "person"}
            mock_model.task = "detect"

            from backend.app import load_model, cache
            old_cache = dict(cache)
            try:
                cache.clear()
                with patch("backend.app.ROOT", root), \
                     patch.dict(os.environ, {}, clear=False), \
                     patch("ultralytics.YOLO", return_value=mock_model) as mock_yolo:
                    os.environ.pop("SHWD_YOLOV8_WEIGHTS", None)

                    # 1. First load: matching active SHA precaches model
                    m1 = load_model("yolov8")
                    self.assertIs(m1, mock_model)
                    self.assertEqual(mock_yolo.call_count, 1)

                    # 2. Cache hit without reloading YOLO
                    m2 = load_model("yolov8")
                    self.assertIs(m2, mock_model)
                    self.assertEqual(mock_yolo.call_count, 1)

                    # 3. Registry changes active SHA to mismatched value
                    mismatched_sha = "0123456789abcdef" * 4
                    active_file.write_text(json.dumps({
                        "version": 1,
                        "models": {
                            "yolov8": {
                                "weights": "runs/yolov8n_occlusion_20261021_cpu/weights/best.pt",
                                "sha256": mismatched_sha,
                            }
                        }
                    }), encoding="utf-8")

                    # 4. load_model raises ValueError comparing active entry SHA with manifest SHA even if cache loaded before change
                    with self.assertRaises(ValueError) as ctx:
                        load_model("yolov8")
                    self.assertIn("Active registry SHA256 does not match manifest SHA256", str(ctx.exception))

                    # 5. Unless explicit env weights are provided
                    with patch.dict(os.environ, {"SHWD_YOLOV8_WEIGHTS": str(weights_file)}):
                        env_model = load_model("yolov8")
                        self.assertIs(env_model, mock_model)
            finally:
                cache.clear()
                cache.update(old_cache)

    def test_pipeline_query_default_and_validation(self):
        detector = make_mock_detector([])
        verifier = make_mock_verifier(verify_return=[])
        with patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_verifier", return_value=verifier):
            res_default = self.upload(query="model=yolov8&confidence=0.35")
            self.assertEqual(res_default.status_code, 200)
            self.assertNotIn("pipeline", res_default.json())
            self.assertNotIn("robustParameters", res_default.json())
            verifier.verify.assert_called_once()

            verifier.verify.reset_mock()
            res_explicit = self.upload(query="model=yolov8&confidence=0.35&pipeline=baseline")
            self.assertEqual(res_explicit.status_code, 200)
            self.assertNotIn("pipeline", res_explicit.json())
            self.assertNotIn("robustParameters", res_explicit.json())
            verifier.verify.assert_called_once()

        for bad in ("unknown", "robust_v2", "123", ""):
            res_bad = self.upload(query=f"model=yolov8&confidence=0.35&pipeline={bad}")
            self.assertEqual(res_bad.status_code, 422)

    def test_robust_resource_unavailable_returns_503(self):
        detector = make_mock_detector([{"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.88}])
        secret_path = r"D:\PrivatePath\SecretFolder\supervised_head.json"
        with patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_robust_resources", side_effect=OSError(f"Supervised head parameters not found: {secret_path}")):
            response = self.upload(query="model=yolov8&confidence=0.35&pipeline=robust")
            self.assertEqual(response.status_code, 503)
            detail = response.json().get("detail", "")
            self.assertNotIn("PrivatePath", detail)
            self.assertNotIn("SecretFolder", detail)
            self.assertNotIn(secret_path, detail)
            self.assertIn("supervised_head.json", detail)
            self.assertNotIn("detections", response.json())

    def test_robust_proposal_extraction_adapter_and_malformed_fail_closed(self):
        detector = make_mock_detector([{"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.9}])
        mock_head_params = {
            "threshold": 0.53,
            "crop_expansion": 0.12,
            "encoder_sha256": "mock_sha",
            "method": "supervised_head",
        }
        mock_candidate = {
            "box": [12.0, 12.0, 48.0, 48.0],
            "classId": 0,
            "rawClassId": 0,
            "confidence": 0.85,
            "rawConfidence": 0.85,
            "label": "hat",
        }
        proposals_dict = {
            "source_candidates": [mock_candidate],
            "merged_detections": [mock_candidate],
            "detections": [mock_candidate],
            "latency_ms": 10.0,
        }

        # 1. Proves a dict result with merged_detections is converted to the list passed to the next cascade stage
        with patch("backend.app.load_model", return_value=detector), \
             patch("backend.app.load_robust_resources", return_value=(mock_head_params, MagicMock(), MagicMock())), \
             patch("backend.app._call_propose_heads", return_value=proposals_dict), \
             patch("backend.app.add_mirrored_proposals", return_value=[mock_candidate]) as mock_add_mirrored, \
             patch("backend.app.refine_clipped_proposals", return_value=[mock_candidate]), \
             patch("backend.app.classify_proposals", return_value=[mock_candidate]), \
             patch("backend.app.associate_with_baseline", return_value=[mock_candidate]), \
             patch("backend.app.load_verifier", return_value=make_mock_verifier()):

            response = self.upload(query="model=yolov8&confidence=0.35&pipeline=robust")
            self.assertEqual(response.status_code, 200)
            mock_add_mirrored.assert_called_once()
            passed_proposals = mock_add_mirrored.call_args[0][2]
            self.assertIsInstance(passed_proposals, list)
            self.assertNotIsInstance(passed_proposals, dict)
            self.assertEqual(len(passed_proposals), 2)
            self.assertEqual(passed_proposals[1], mock_candidate)
            data = response.json()
            self.assertEqual(data["pipeline"], "robust")
            self.assertIn("detections", data)

        # 2. Proves malformed results produce HTTP 503 and cascade stops
        malformed_cases = [
            {"wrong_key": [mock_candidate]},
            {"merged_detections": "not-a-sequence"},
            {"merged_detections": [123, 456]},
            {"merged_detections": None},
            None,
            "invalid_string",
            42,
            [123],
            {"merged_detections": 42},
        ]
        for malformed in malformed_cases:
            with patch("backend.app.load_model", return_value=detector), \
                 patch("backend.app.load_robust_resources", return_value=(mock_head_params, MagicMock(), MagicMock())), \
                 patch("backend.app._call_propose_heads", return_value=malformed), \
                 patch("backend.app.add_mirrored_proposals") as mock_add_mirrored:

                resp = self.upload(query="model=yolov8&confidence=0.35&pipeline=robust")
                self.assertEqual(resp.status_code, 503)
                self.assertNotIn("detections", resp.json())
                mock_add_mirrored.assert_not_called()

        # 3. Direct unit assertions on extract_proposals
        self.assertEqual(extract_proposals({"merged_detections": [mock_candidate]}), [mock_candidate])
        self.assertEqual(extract_proposals({"detections": [mock_candidate]}), [mock_candidate])
        self.assertEqual(extract_proposals([mock_candidate]), [mock_candidate])
        self.assertEqual(extract_proposals({"merged_detections": []}), [])
        with self.assertRaises(ValueError):
            extract_proposals({"merged_detections": "invalid"})
        with self.assertRaises(ValueError):
            extract_proposals({"wrong_key": []})
        with self.assertRaises(ValueError):
            extract_proposals(None)
        with self.assertRaises(ValueError):
            extract_proposals([123])


class RobustSemanticGateTests(unittest.TestCase):
    def request(self, verifier, *, unavailable=False, enabled=True):
        from contextlib import ExitStack
        detection = {"classId": 0, "label": "hat", "confidence": .91,
                     "box": [8, 8, 48, 48], "classification": {"pHardhat": .97},
                     "association": {"source": "refined_candidate"}}
        image = io.BytesIO()
        Image.new("RGB", (64, 64)).save(image, format="PNG")
        params = {"threshold": .53, "encoder_sha256": "mock_sha"}
        with ExitStack() as stack:
            for name, value in (("load_model", make_mock_detector([detection])),
                                ("load_robust_resources", (params, MagicMock(), MagicMock())),
                                ("_call_propose_heads", [detection]),
                                ("add_mirrored_proposals", [detection]),
                                ("refine_clipped_proposals", [detection]),
                                ("classify_proposals", [detection]),
                                ("associate_with_baseline", [detection])):
                stack.enter_context(patch("backend.app." + name, return_value=copy.deepcopy(value)))
            stack.enter_context(patch.dict(os.environ, {"SHWD_HELMET_VERIFIER": "off",
                                                      "SHWD_RIDING_HELMET_GATE": "on" if enabled else "off"}))
            if unavailable:
                stack.enter_context(patch("backend.app.load_verifier", side_effect=OSError("Verifier unavailable")))
            else:
                stack.enter_context(patch("backend.app.load_verifier", return_value=verifier))
            response = TestClient(app).post("/api/predict?model=yolov8&pipeline=robust",
                                           files={"file": ("image.png", image.getvalue(), "image/png")})
        return response

    def test_verified_baseline_hat_is_not_downgraded_by_robust_classifier(self):
        detections = [{
            "classId": 1,
            "label": "person",
            "confidence": 0.62,
            "rawClassId": 1,
            "verification": {"status": "rejected", "reason": "weak_crop"},
        }]
        sources = [{
            "classId": 1,
            "rawClassId": 1,
            "association": {
                "baseline": {
                    "classId": 0,
                    "rawClassId": 0,
                    "box": [10, 10, 50, 50],
                    "baselineVerification": {"status": "verified", "margin": 0.02},
                }
            },
        }]
        result, count = preserve_verified_baseline_hats(detections, sources)
        self.assertEqual(count, 1)
        self.assertEqual(result[0]["classId"], 0)
        self.assertEqual(result[0]["label"], "hat")
        self.assertEqual(result[0]["semanticGuard"], "baseline_verified_hat_preserved")

    def test_strong_construction_consensus_recovers_negative_category_rejection(self):
        detections = [{
            "classId": 1,
            "label": "person",
            "confidence": 0.70,
            "rawConfidence": 0.70,
            "rawClassId": 0,
            "box": [267, 122, 289, 146],
            "classification": {"pHardhat": 0.95},
            "headPresence": {"margin": 0.025},
            "verification": {
                "status": "rejected",
                "rejectedCategories": ["motorcycle_helmet", "bicycle_sports_helmet"],
            },
        }]
        sources = [copy.deepcopy(detections[0])]
        result, count = preserve_construction_detector_hats(
            detections, sources, 500, 376, scene_margin=0.07
        )
        self.assertEqual(count, 1)
        self.assertEqual(result[0]["classId"], 0)
        self.assertEqual(result[0]["label"], "hat")
        self.assertEqual(result[0]["verification"]["rejectedCategories"], [])

    def test_rejected_new_raw_hat_is_not_rendered_as_person(self):
        result, count = suppress_rejected_raw_hat_candidates([{
            "classId": 1,
            "label": "person",
            "rawClassId": 0,
            "association": {"source": "new_supported_candidate"},
            "verification": {"status": "rejected", "reason": "low_confidence_helmet_ambiguity"},
        }])
        self.assertEqual(result, [])
        self.assertEqual(count, 1)

    def test_rejected_refined_raw_hat_is_not_rendered_as_person(self):
        result, count = suppress_rejected_raw_hat_candidates([{
            "classId": 1,
            "label": "person",
            "rawClassId": 0,
            "association": {
                "source": "refined_candidate",
                "baseline": {"classId": 0, "rawClassId": 0},
            },
            "verification": {"status": "rejected", "reason": "low_confidence_helmet_ambiguity"},
        }])
        self.assertEqual(result, [])
        self.assertEqual(count, 1)

    def test_unverified_raw_hat_candidate_is_not_rendered_as_person(self):
        result, count = suppress_rejected_raw_hat_candidates([{
            "classId": 1,
            "label": "person",
            "rawClassId": 0,
            "association": {"source": "small_head_rescue"},
        }])
        self.assertEqual(result, [])
        self.assertEqual(count, 1)

    def test_low_head_presence_raw_hat_body_candidate_is_suppressed(self):
        result, count = suppress_rejected_raw_hat_candidates([{
            "classId": 1,
            "label": "person",
            "rawClassId": 0,
            "association": {"source": "refined_candidate"},
            "headPresence": {"margin": -0.01},
            "verification": {"status": "rejected", "reason": "insufficient_helmet_evidence"},
        }])
        self.assertEqual(result, [])
        self.assertEqual(count, 1)

    def test_uncertain_raw_hat_body_candidate_is_suppressed_before_projection(self):
        result, count = suppress_rejected_raw_hat_candidates([{
            "classId": 2,
            "label": "uncertain",
            "rawClassId": 0,
            "association": {"source": "new_supported_candidate"},
            "headPresence": {"margin": 0.002},
            "verification": {"status": "rejected", "reason": "insufficient_helmet_evidence"},
        }])
        self.assertEqual(result, [])
        self.assertEqual(count, 1)

    def test_robust_cannot_bypass_semantic_gate_and_preserves_raw_metadata(self):
        def reject(picture, detections):
            output = copy.deepcopy(detections)
            output[0].update(classId=2, label="uncertain", rawClassId=0,
                             verification={"status": "uncertain", "reason": "non_industrial_helmet"})
            return output
        verifier = make_mock_verifier(verify_side_effect=reject)
        response = self.request(verifier)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        verifier.verify.assert_called_once()
        self.assertEqual(data["counts"], {"hat": 0, "person": 1})
        self.assertEqual(data["detections"][0]["classId"], 1)
        self.assertEqual(data["detections"][0]["verification"]["status"], "rejected")
        self.assertEqual(data["detections"][0]["classification"], {"pHardhat": .97})
        self.assertEqual(data["detections"][0]["association"], {"source": "refined_candidate"})
        self.assertEqual(data["rawDetections"][0]["classId"], 0)
        self.assertEqual(data["rawDetections"][0]["confidence"], .91)
        self.assertEqual(data["verification"]["method"], "supervised_head")
        self.assertTrue(data["verification"]["semanticGateApplied"])

    def test_robust_missing_or_failing_verifier_returns_503(self):
        for unavailable in (True, False):
            verifier = make_mock_verifier(verify_side_effect=RuntimeError("Encoder unavailable"))
            response = self.request(verifier, unavailable=unavailable)
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("detections", response.json())

    def test_unapproved_candidate_is_not_applied_by_default(self):
        verifier = make_mock_verifier(verify_side_effect=RuntimeError("Must not be used"))
        response = self.request(verifier, enabled=False)
        self.assertEqual(response.status_code, 200)
        verifier.verify.assert_not_called()
        self.assertEqual(response.json()["counts"], {"hat": 1, "person": 0})
        self.assertFalse(response.json()["verification"]["semanticGateApplied"])

    def test_negative_scene_margin_applies_candidate_gate(self):
        def reject(picture, detections):
            output = copy.deepcopy(detections)
            output[0].update(classId=2, label="uncertain", rawClassId=0,
                             verification={"status": "uncertain", "reason": "non_industrial_helmet"})
            return output

        verifier = make_mock_verifier(verify_side_effect=reject, scene_margin=-0.08)
        response = self.request(verifier)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        verifier.scene_category_margin.assert_called_once()
        verifier.verify.assert_called_once()
        self.assertEqual(data["counts"], {"hat": 0, "person": 1})
        self.assertEqual(data["detections"][0]["classId"], 1)
        self.assertEqual(data["detections"][0]["verification"]["status"], "rejected")
        self.assertEqual(data["rawDetections"][0]["classId"], 0)
        self.assertTrue(data["verification"]["semanticGateApplied"])
        self.assertIn("sceneGate", data["verification"])
        self.assertEqual(data["verification"]["sceneGate"]["margin"], -0.08)
        self.assertEqual(data["verification"]["sceneGate"]["threshold"], 0.0)
        self.assertTrue(data["verification"]["sceneGate"]["applied"])

    def test_non_negative_scene_margin_still_verifies_each_hat_candidate(self):
        verifier = make_mock_verifier(scene_margin=0.15)
        response = self.request(verifier)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        verifier.scene_category_margin.assert_called_once()
        verifier.verify.assert_called_once()
        self.assertEqual(data["counts"], {"hat": 1, "person": 0})
        self.assertEqual(data["detections"][0]["classId"], 0)
        self.assertEqual(data["detections"][0]["label"], "hat")
        self.assertEqual(data["rawDetections"][0]["classId"], 0)
        self.assertTrue(data["verification"]["semanticGateApplied"])
        self.assertIn("sceneGate", data["verification"])
        self.assertEqual(data["verification"]["sceneGate"]["margin"], 0.15)
        self.assertEqual(data["verification"]["sceneGate"]["threshold"], 0.0)
        self.assertTrue(data["verification"]["sceneGate"]["applied"])

    def test_scene_scoring_failure_returns_503(self):
        verifier = make_mock_verifier()
        verifier.scene_category_margin.side_effect = RuntimeError("Scene encoding failed: hardware fault")
        response = self.request(verifier)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("detections", response.json())
        verifier.verify.assert_not_called()

    def test_scene_scoring_non_finite_returns_503(self):
        verifier = make_mock_verifier(scene_margin=float("nan"))
        response = self.request(verifier)
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("detections", response.json())
        verifier.verify.assert_not_called()

    def test_motorcycle_edge_verifier_rejection_cannot_be_overridden(self):
        """Prove motorcycle helmet edge candidate rejected by verifier cannot be overridden by edge rescue."""
        from contextlib import ExitStack
        edge_candidate = {
            "classId": 0,
            "label": "hat",
            "confidence": 0.88,
            "rawConfidence": 0.88,
            "rawClassId": 0,
            "box": [0, 8, 30, 48],
            "classification": {"pHardhat": 0.95},
            "association": {"source": "refined_candidate"},
            "rescue": {"method": "edge_partial_detector_confirmed", "rawConfidence": 0.88},
        }

        # Motorcycle rejection by verifier: status='uncertain', rejectedCategories=['motorcycle_helmet']
        def reject_motorcycle(picture, detections, *args, **kwargs):
            out = copy.deepcopy(detections)
            out[0].update(
                classId=2,
                label="uncertain",
                rawClassId=0,
                verification={
                    "status": "uncertain",
                    "reason": "non_industrial_helmet",
                    "rejectedCategories": ["motorcycle_helmet"],
                },
            )
            return out

        verifier = make_mock_verifier(verify_side_effect=reject_motorcycle)
        image = io.BytesIO()
        Image.new("RGB", (64, 64)).save(image, format="PNG")
        params = {"threshold": 0.53, "encoder_sha256": "mock_sha"}

        with ExitStack() as stack:
            for name, value in (
                ("load_model", make_mock_detector([edge_candidate])),
                ("load_robust_resources", (params, MagicMock(), MagicMock())),
                ("_call_propose_heads", [edge_candidate]),
                ("add_mirrored_proposals", [edge_candidate]),
                ("refine_clipped_proposals", [edge_candidate]),
                ("classify_proposals", [edge_candidate]),
                ("associate_with_baseline", [edge_candidate]),
                ("load_verifier", verifier),
            ):
                stack.enter_context(patch("backend.app." + name, return_value=copy.deepcopy(value)))
            stack.enter_context(
                patch.dict(os.environ, {"SHWD_HELMET_VERIFIER": "off", "SHWD_RIDING_HELMET_GATE": "on"})
            )
            response = TestClient(app).post(
                "/api/predict?model=yolov8&pipeline=robust",
                files={"file": ("image.png", image.getvalue(), "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        # Motorcycle rejection CANNOT be overridden to hat -> must remain person
        self.assertEqual(data["counts"], {"hat": 0, "person": 1})
        self.assertEqual(data["detections"][0]["classId"], 1)
        self.assertEqual(data["detections"][0]["label"], "person")
        # Raw detector confidence must remain unchanged
        self.assertEqual(data["detections"][0]["confidence"], 0.88)

    def test_robust_scene_consistency_veto_downgrades_weak_candidate_end_to_end(self):
        """Prove observed failure: weak candidate (0.02364) in negative scene (-0.01457) is vetoed end-to-end."""
        from contextlib import ExitStack
        candidate = {
            "classId": 0,
            "label": "hat",
            "confidence": 0.88,
            "rawConfidence": 0.88,
            "rawClassId": 0,
            "box": [10, 10, 50, 50],
            "classification": {"pHardhat": 0.95},
            "association": {"source": "refined_candidate"},
        }

        def verify_weak_motorcycle(picture, detections, *args, **kwargs):
            out = copy.deepcopy(detections)
            out[0].update(
                classId=0,
                label="hat",
                rawClassId=0,
                verification={
                    "status": "verified",
                    "margin": 0.045,
                    "categoryMargins": {"motorcycle_helmet": 0.02364},
                },
            )
            return out

        verifier = make_mock_verifier(verify_side_effect=verify_weak_motorcycle, scene_margin=-0.01457)
        image = io.BytesIO()
        Image.new("RGB", (64, 64)).save(image, format="PNG")
        params = {"threshold": 0.53, "encoder_sha256": "mock_sha"}

        with ExitStack() as stack:
            for name, value in (
                ("load_model", make_mock_detector([candidate])),
                ("load_robust_resources", (params, MagicMock(), MagicMock())),
                ("_call_propose_heads", [candidate]),
                ("add_mirrored_proposals", [candidate]),
                ("refine_clipped_proposals", [candidate]),
                ("classify_proposals", [candidate]),
                ("associate_with_baseline", [candidate]),
                ("load_verifier", verifier),
            ):
                stack.enter_context(patch("backend.app." + name, return_value=copy.deepcopy(value)))
            stack.enter_context(
                patch.dict(os.environ, {"SHWD_HELMET_VERIFIER": "off", "SHWD_RIDING_HELMET_GATE": "on"})
            )
            response = TestClient(app).post(
                "/api/predict?model=yolov8&pipeline=robust",
                files={"file": ("image.png", image.getvalue(), "image/png")},
            )

        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["counts"], {"hat": 0, "person": 1})
        self.assertEqual(data["detections"][0]["classId"], 1)
        self.assertEqual(data["detections"][0]["label"], "person")
        self.assertEqual(data["detections"][0]["rawClassId"], 0)
        self.assertEqual(data["detections"][0]["confidence"], 0.88)
        self.assertEqual(data["detections"][0]["verification"]["status"], "rejected")
        self.assertEqual(data["verification"]["sceneGate"]["weakCandidateVetoCount"], 1)
        self.assertEqual(data["verification"]["sceneVetoCount"], 1)


class SceneConsistencyVetoTests(unittest.TestCase):
    """Focused unit tests for apply_scene_consistency_veto helper."""

    def test_rejects_observed_weak_candidate(self):
        """Observed failure: weak motorcycle candidate (0.02364 <= 0.03) in negative scene (-0.01457) is downgraded."""
        candidate = {
            "classId": 0,
            "label": "hat",
            "confidence": 0.88,
            "rawConfidence": 0.88,
            "rawClassId": 0,
            "box": [12.0, 14.0, 52.0, 54.0],
            "verification": {
                "status": "verified",
                "margin": 0.045,
                "categoryMargins": {
                    "motorcycle_helmet": 0.02364,
                    "bicycle_sports_helmet": 0.08,
                },
            },
        }
        result, count = apply_scene_consistency_veto(
            [candidate],
            scene_margin=-0.01457,
            scene_threshold=0.0,
        )
        self.assertEqual(count, 1)
        self.assertEqual(len(result), 1)
        item = result[0]
        self.assertEqual(item["classId"], 2)
        self.assertEqual(item["label"], "uncertain")
        self.assertEqual(item["rawClassId"], 0)
        self.assertEqual(item["confidence"], 0.88)
        self.assertEqual(item["rawConfidence"], 0.88)
        self.assertEqual(item["box"], [12.0, 14.0, 52.0, 54.0])
        self.assertEqual(item["verification"]["status"], "uncertain")
        self.assertEqual(item["verification"]["reason"], "scene_inconsistent_weak_motorcycle_margin")
        self.assertAlmostEqual(item["verification"]["sceneConsistency"]["sceneMargin"], -0.01457)
        self.assertAlmostEqual(item["verification"]["sceneConsistency"]["sceneThreshold"], 0.0)
        self.assertAlmostEqual(item["verification"]["sceneConsistency"]["motorcycleHelmetMargin"], 0.02364)
        self.assertAlmostEqual(item["verification"]["sceneConsistency"]["weakMarginThreshold"], 0.03)

        # Projection maps internal classId 2 to person (classId 1, status rejected)
        projected = project_binary_detections(result, 640, 640)
        self.assertEqual(len(projected), 1)
        self.assertEqual(projected[0]["classId"], 1)
        self.assertEqual(projected[0]["label"], "person")
        self.assertEqual(projected[0]["rawClassId"], 0)
        self.assertEqual(projected[0]["confidence"], 0.88)
        self.assertEqual(projected[0]["box"], [12.0, 14.0, 52.0, 54.0])
        self.assertEqual(projected[0]["verification"]["status"], "rejected")

    def test_preserves_strong_candidate(self):
        """Candidate with strong motorcycle margin (> 0.03) is preserved despite negative scene margin."""
        candidate = {
            "classId": 0,
            "label": "hat",
            "confidence": 0.92,
            "box": [20.0, 20.0, 60.0, 60.0],
            "verification": {
                "status": "verified",
                "margin": 0.12,
                "categoryMargins": {
                    "motorcycle_helmet": 0.085,
                },
            },
        }
        result, count = apply_scene_consistency_veto(
            [candidate],
            scene_margin=-0.01457,
            scene_threshold=0.0,
        )
        self.assertEqual(count, 0)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["classId"], 0)
        self.assertEqual(result[0]["label"], "hat")
        self.assertEqual(result[0]["confidence"], 0.92)
        self.assertEqual(result[0]["verification"]["status"], "verified")
        self.assertEqual(result[0]["verification"]["categoryMargins"]["motorcycle_helmet"], 0.085)

    def test_preserves_all_candidates_when_scene_is_positive(self):
        """When scene margin is positive (construction worksite), all candidates are preserved."""
        weak_candidate = {
            "classId": 0,
            "label": "hat",
            "confidence": 0.88,
            "box": [10.0, 10.0, 40.0, 40.0],
            "verification": {
                "status": "verified",
                "categoryMargins": {"motorcycle_helmet": 0.02364},
            },
        }
        strong_candidate = {
            "classId": 0,
            "label": "hat",
            "confidence": 0.95,
            "box": [60.0, 60.0, 90.0, 90.0],
            "verification": {
                "status": "verified",
                "categoryMargins": {"motorcycle_helmet": 0.11},
            },
        }
        person_detection = {
            "classId": 1,
            "label": "person",
            "confidence": 0.82,
            "box": [100.0, 100.0, 150.0, 200.0],
        }
        detections = [weak_candidate, strong_candidate, person_detection]

        # Construction scene has positive margin (observed ~ 0.07-0.12)
        result, count = apply_scene_consistency_veto(
            detections,
            scene_margin=0.095,
            scene_threshold=0.0,
        )
        self.assertEqual(count, 0)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["classId"], 0)
        self.assertEqual(result[0]["label"], "hat")
        self.assertEqual(result[0]["verification"]["status"], "verified")
        self.assertEqual(result[1]["classId"], 0)
        self.assertEqual(result[1]["label"], "hat")
        self.assertEqual(result[1]["verification"]["status"], "verified")
        self.assertEqual(result[2]["classId"], 1)
        self.assertEqual(result[2]["label"], "person")

    def test_no_input_mutation(self):
        """Helper never mutates input detection list or contained dicts/sub-dicts."""
        candidate_weak = {
            "classId": 0,
            "label": "hat",
            "confidence": 0.88,
            "box": [10.0, 10.0, 40.0, 40.0],
            "verification": {
                "status": "verified",
                "categoryMargins": {"motorcycle_helmet": 0.015},
            },
        }
        candidate_strong = {
            "classId": 0,
            "label": "hat",
            "confidence": 0.91,
            "box": [50.0, 50.0, 80.0, 80.0],
            "verification": {
                "status": "verified",
                "categoryMargins": {"motorcycle_helmet": 0.06},
            },
        }
        person = {
            "classId": 1,
            "label": "person",
            "confidence": 0.79,
            "box": [90.0, 90.0, 130.0, 130.0],
        }
        uncertain = {
            "classId": 2,
            "label": "uncertain",
            "rawClassId": 0,
            "confidence": 0.65,
            "box": [140.0, 140.0, 170.0, 170.0],
            "verification": {"status": "uncertain", "reason": "already_uncertain"},
        }
        inputs = [candidate_weak, candidate_strong, person, uncertain]
        snapshot = copy.deepcopy(inputs)

        result, count = apply_scene_consistency_veto(
            inputs,
            scene_margin=-0.02,
            scene_threshold=0.0,
        )
        self.assertEqual(count, 1)
        # Inputs must be completely unchanged
        self.assertEqual(inputs, snapshot)
        self.assertIsNot(result, inputs)
        for out_det, in_det in zip(result, inputs):
            self.assertIsNot(out_det, in_det)
            if "verification" in in_det and "verification" in out_det:
                self.assertIsNot(out_det["verification"], in_det["verification"])


class RobustPostprocessFastPathTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        img = io.BytesIO()
        Image.new("RGB", (640, 640)).save(img, format="JPEG")
        self.jpeg_640 = img.getvalue()

        img_small = io.BytesIO()
        Image.new("RGB", (32, 24)).save(img_small, format="JPEG")
        self.jpeg_small = img_small.getvalue()

        self.mock_head_params = {
            "threshold": 0.53,
            "crop_expansion": 0.12,
            "encoder_sha256": "mock_sha",
            "method": "supervised_head",
        }
        self.mock_candidate = {
            "box": [100.0, 100.0, 200.0, 200.0],
            "classId": 0,
            "rawClassId": 0,
            "confidence": 0.88,
            "rawConfidence": 0.88,
            "label": "hat",
        }

    def _run_request(
        self,
        raw_proposals,
        image_bytes=None,
        verifier=None,
        custom_detector=None,
    ):
        from contextlib import ExitStack

        detector = custom_detector or make_mock_detector([self.mock_candidate])
        verifier_inst = verifier or make_mock_verifier(scene_margin=0.05)
        image_data = image_bytes or self.jpeg_640

        def mock_classify(picture, proposals, *args, **kwargs):
            out = copy.deepcopy(proposals)
            for p in out:
                p["classification"] = {"pHardhat": 0.95}
                p["classProbability"] = 0.95
            return out

        def mock_associate(baseline, candidates, *args, **kwargs):
            out = copy.deepcopy(candidates)
            for c in out:
                c["association"] = {"source": "refined_candidate"}
            return out

        with ExitStack() as stack:
            mock_mirror = stack.enter_context(
                patch("backend.app.add_mirrored_proposals", side_effect=lambda *a, **k: copy.deepcopy(a[2]))
            )
            mock_refine = stack.enter_context(
                patch("backend.app.refine_clipped_proposals", side_effect=lambda *a, **k: copy.deepcopy(a[2]))
            )
            mock_rescue = stack.enter_context(
                patch("backend.app.rescue_small_heads", side_effect=lambda *a, **k: copy.deepcopy(a[2]))
            )
            stack.enter_context(patch("backend.app.load_model", return_value=detector))
            stack.enter_context(
                patch("backend.app.load_robust_resources", return_value=(self.mock_head_params, MagicMock(), MagicMock()))
            )
            if raw_proposals is not None:
                stack.enter_context(patch("backend.app._call_propose_heads", return_value=raw_proposals))
            stack.enter_context(patch("backend.app.classify_proposals", side_effect=mock_classify))
            stack.enter_context(patch("backend.app.associate_with_baseline", side_effect=mock_associate))
            stack.enter_context(patch("backend.app.load_verifier", return_value=verifier_inst))
            stack.enter_context(
                patch.dict(os.environ, {"SHWD_HELMET_VERIFIER": "off", "SHWD_RIDING_HELMET_GATE": "on"})
            )

            resp = self.client.post(
                "/api/predict?model=yolov8&confidence=0.35&pipeline=robust",
                files={"file": ("frame.jpg", image_data, "image/jpeg")},
            )
        return resp, mock_mirror, mock_refine, mock_rescue

    def test_fast_path_when_full_frame_only_true(self):
        raw_proposals = {
            "merged_detections": [self.mock_candidate],
            "fullFrameOnly": True,
            "supplemental_scans": {"fullFrameOnly": True, "enabled": False, "reason": "confident_interior_candidates"},
        }
        resp, m_mir, m_ref, m_res = self._run_request(raw_proposals)
        self.assertEqual(resp.status_code, 200)
        m_mir.assert_not_called()
        m_ref.assert_not_called()
        m_res.assert_not_called()
        data = resp.json()
        self.assertTrue(data["robustParameters"]["fullFrameOnly"])
        self.assertTrue(data["robustParameters"]["postprocessFastPath"])
        self.assertGreaterEqual(len(data["detections"]), 1)
        self.assertEqual(data["counts"]["hat"], 1)

    def test_fast_path_when_supplemental_scans_full_frame_only_true(self):
        raw_proposals = {
            "merged_detections": [self.mock_candidate],
            "supplemental_scans": {"fullFrameOnly": True, "enabled": False, "reason": "confident_interior_candidates"},
        }
        resp, m_mir, m_ref, m_res = self._run_request(raw_proposals)
        self.assertEqual(resp.status_code, 200)
        m_mir.assert_not_called()
        m_ref.assert_not_called()
        m_res.assert_not_called()
        data = resp.json()
        self.assertTrue(data["robustParameters"]["fullFrameOnly"])
        self.assertTrue(data["robustParameters"]["postprocessFastPath"])

    def test_normal_path_when_full_frame_only_false(self):
        raw_proposals = {
            "merged_detections": [self.mock_candidate],
            "fullFrameOnly": False,
            "supplemental_scans": {"fullFrameOnly": False, "enabled": True, "reason": "tiny_candidates"},
        }
        resp, m_mir, m_ref, m_res = self._run_request(raw_proposals)
        self.assertEqual(resp.status_code, 200)
        m_mir.assert_called_once()
        m_ref.assert_called_once()
        m_res.assert_called_once()
        data = resp.json()
        self.assertFalse(data["robustParameters"]["fullFrameOnly"])
        self.assertFalse(data["robustParameters"]["postprocessFastPath"])

    def test_normal_path_when_full_frame_only_missing(self):
        raw_proposals = {
            "merged_detections": [self.mock_candidate],
        }
        resp, m_mir, m_ref, m_res = self._run_request(raw_proposals)
        self.assertEqual(resp.status_code, 200)
        m_mir.assert_called_once()
        m_ref.assert_called_once()
        m_res.assert_called_once()
        data = resp.json()
        self.assertFalse(data["robustParameters"]["postprocessFastPath"])

    def test_normal_path_when_raw_proposals_is_sequence(self):
        raw_proposals = [self.mock_candidate]
        resp, m_mir, m_ref, m_res = self._run_request(raw_proposals)
        self.assertEqual(resp.status_code, 200)
        m_mir.assert_called_once()
        m_ref.assert_called_once()
        m_res.assert_called_once()
        data = resp.json()
        self.assertFalse(data["robustParameters"]["postprocessFastPath"])

    def test_normal_path_when_full_frame_only_is_non_boolean(self):
        for bad_val in ("true", 1, [True], None):
            raw_proposals = {
                "merged_detections": [self.mock_candidate],
                "fullFrameOnly": bad_val,
            }
            resp, m_mir, m_ref, m_res = self._run_request(raw_proposals)
            self.assertEqual(resp.status_code, 200)
            m_mir.assert_called_once()
            m_ref.assert_called_once()
            m_res.assert_called_once()
            data = resp.json()
            self.assertFalse(data["robustParameters"]["postprocessFastPath"])

    def test_normal_path_when_top_level_is_false_despite_nested_true(self):
        raw_proposals = {
            "merged_detections": [self.mock_candidate],
            "fullFrameOnly": False,
            "supplemental_scans": {"fullFrameOnly": True},
        }
        resp, m_mir, m_ref, m_res = self._run_request(raw_proposals)
        self.assertEqual(resp.status_code, 200)
        m_mir.assert_called_once()
        m_ref.assert_called_once()
        m_res.assert_called_once()
        data = resp.json()
        self.assertFalse(data["robustParameters"]["postprocessFastPath"])
        self.assertFalse(data["robustParameters"]["fullFrameOnly"])

    def test_fast_path_preserves_semantic_verification_and_veto(self):
        def reject_motorcycle(picture, dets, *args, **kwargs):
            out = copy.deepcopy(dets)
            out[0].update(
                classId=2,
                label="uncertain",
                rawClassId=0,
                verification={"status": "uncertain", "reason": "non_industrial_helmet"},
            )
            return out

        verifier = make_mock_verifier(verify_side_effect=reject_motorcycle, scene_margin=-0.05)
        raw_proposals = {
            "merged_detections": [self.mock_candidate],
            "fullFrameOnly": True,
        }
        resp, m_mir, m_ref, m_res = self._run_request(raw_proposals, verifier=verifier)
        self.assertEqual(resp.status_code, 200)
        m_mir.assert_not_called()
        m_ref.assert_not_called()
        m_res.assert_not_called()
        data = resp.json()
        self.assertTrue(data["robustParameters"]["postprocessFastPath"])
        self.assertEqual(data["counts"], {"hat": 0, "person": 1})
        self.assertEqual(data["detections"][0]["classId"], 1)
        self.assertEqual(data["detections"][0]["label"], "person")
        self.assertEqual(data["detections"][0]["verification"]["status"], "rejected")

    def test_natural_full_frame_determination_end_to_end(self):
        # 1. Confident interior candidates trigger fullFrameOnly=True naturally
        dets_interior = [
            {"box": [100.0, 100.0, 200.0, 200.0], "classId": 0, "confidence": 0.90},
            {"box": [300.0, 300.0, 400.0, 400.0], "classId": 1, "confidence": 0.85},
        ]
        detector_interior = make_mock_detector(dets_interior)
        resp, m_mir, m_ref, m_res = self._run_request(
            raw_proposals=None, custom_detector=detector_interior, image_bytes=self.jpeg_640
        )
        self.assertEqual(resp.status_code, 200)
        m_mir.assert_not_called()
        m_ref.assert_not_called()
        m_res.assert_not_called()
        data = resp.json()
        self.assertTrue(data["robustParameters"]["fullFrameOnly"])
        self.assertTrue(data["robustParameters"]["postprocessFastPath"])

        # 2. Candidate touching frame edge triggers supplemental scans naturally
        dets_edge = [
            {"box": [1.0, 100.0, 100.0, 200.0], "classId": 0, "confidence": 0.90},
            {"box": [300.0, 300.0, 400.0, 400.0], "classId": 1, "confidence": 0.85},
        ]
        detector_edge = make_mock_detector(dets_edge)
        resp_edge, m_mir2, m_ref2, m_res2 = self._run_request(
            raw_proposals=None, custom_detector=detector_edge, image_bytes=self.jpeg_640
        )
        self.assertEqual(resp_edge.status_code, 200)
        m_mir2.assert_called_once()
        m_ref2.assert_called_once()
        m_res2.assert_called_once()
        data_edge = resp_edge.json()
        self.assertFalse(data_edge["robustParameters"]["fullFrameOnly"])
        self.assertFalse(data_edge["robustParameters"]["postprocessFastPath"])


if __name__ == "__main__":
    unittest.main()

