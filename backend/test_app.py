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

from backend.app import _open_uploaded_image, app, lock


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


def make_mock_verifier(verify_side_effect=None, verify_return=None):
    verifier = MagicMock()
    verifier.verification_info.return_value = {
        "method": "clip",
        "ready": True,
        "threshold": 0.15,
        "minSide": 10,
        "sourceRevision": "mock_rev",
        "weightsSha256": "mock_sha",
    }
    if verify_side_effect is not None:
        verifier.verify.side_effect = verify_side_effect
    elif verify_return is not None:
        verifier.verify.return_value = verify_return
    else:
        verifier.verify.side_effect = lambda picture, dets: copy.deepcopy(dets)
    return verifier


class ApiContractTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        image = io.BytesIO()
        Image.new("RGB", (32, 24)).save(image, format="JPEG")
        self.jpeg = image.getvalue()

    def upload(self, image=None, query="model=yolov8&confidence=0.35"):
        return self.client.post(f"/api/predict?{query}", files={"file": ("frame.jpg", self.jpeg if image is None else image, "image/jpeg")})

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

    def test_class0_rejected_becomes_uncertain_not_person_and_raw_detections_unchanged(self):
        detector = make_mock_detector([{"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.88}])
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
            self.assertEqual(det["classId"], 2)
            self.assertEqual(det["label"], "uncertain")
            self.assertNotEqual(det["label"], "person")
            self.assertEqual(det["verification"]["status"], "uncertain")

            self.assertEqual(len(data["rawDetections"]), 1)
            raw = data["rawDetections"][0]
            self.assertEqual(raw["classId"], 0)
            self.assertEqual(raw["label"], "hat")
            self.assertEqual(raw["confidence"], 0.88)
            self.assertEqual(raw["box"], [10.0, 10.0, 50.0, 50.0])
            self.assertNotIn("verification", raw)

            self.assertEqual(data["counts"], {"hat": 0, "person": 0, "uncertain": 1})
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
        detector = make_mock_detector([{"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.9}])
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
            self.assertEqual(data["counts"], {"hat": 1, "person": 0, "uncertain": 0})
            self.assertEqual(data["counts"]["uncertain"], 0)
            self.assertEqual(len(data["rawDetections"]), 1)
            self.assertEqual(data["rawDetections"][0]["classId"], 0)
            self.assertEqual(data["detections"][0]["classId"], 0)
            self.assertEqual(data["detections"][0]["label"], "hat")
            mock_load_verifier.assert_not_called()

    def test_counts_verified_mixed(self):
        detector = make_mock_detector([
            {"box": [10.0, 10.0, 50.0, 50.0], "classId": 0, "confidence": 0.95},
            {"box": [60.0, 60.0, 90.0, 90.0], "classId": 0, "confidence": 0.70},
            {"box": [100.0, 100.0, 200.0, 200.0], "classId": 1, "confidence": 0.85},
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
            self.assertEqual(data["counts"], {"hat": 1, "person": 1, "uncertain": 1})
            self.assertEqual(len(data["rawDetections"]), 3)
            self.assertEqual([d["classId"] for d in data["rawDetections"]], [0, 0, 1])
            self.assertEqual([d["classId"] for d in data["detections"]], [0, 2, 1])
            self.assertEqual([d["label"] for d in data["detections"]], ["hat", "uncertain", "person"])
            self.assertTrue(data["verification"]["required"])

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


if __name__ == "__main__":
    unittest.main()

