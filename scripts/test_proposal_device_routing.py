import inspect
import io
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from PIL import Image

import backend.app as app_module
from backend.app import _call_propose_heads, _resolve_torch_device, infer


class TestProposalDeviceRouting(unittest.TestCase):
    """Test device routing in proposal functions and the robust pipeline."""

    def test_call_propose_heads_device_routing(self):
        """Mock _get_propose_heads_fn capturing kwargs.

        Verify device None (cuda False/True), explicit 'cpu', and '1'
        resolve to cpu, cuda, cuda:1.
        """
        captured = {}

        def mock_propose_heads(model, image, device=None, **kwargs):
            captured["device"] = device
            captured["kwargs"] = kwargs
            return []

        model = MagicMock()
        image = MagicMock()
        image.width = 640
        image.height = 480

        with patch("backend.app._get_propose_heads_fn", return_value=mock_propose_heads):
            # 1. device=None and torch.cuda.is_available() == False -> 'cpu'
            with patch("torch.cuda.is_available", return_value=False):
                captured.clear()
                _call_propose_heads(model, image, confidence=0.5, device=None)
                self.assertEqual(captured.get("device"), "cpu")

            # 2. device=None and torch.cuda.is_available() == True -> 'cuda'
            with patch("torch.cuda.is_available", return_value=True):
                captured.clear()
                _call_propose_heads(model, image, confidence=0.5, device=None)
                self.assertEqual(captured.get("device"), "cuda")

            # 3. explicit 'cpu' -> 'cpu'
            captured.clear()
            _call_propose_heads(model, image, confidence=0.5, device="cpu")
            self.assertEqual(captured.get("device"), "cpu")

            # 4. explicit '1' -> 'cuda:1'
            captured.clear()
            _call_propose_heads(model, image, confidence=0.5, device="1")
            self.assertEqual(captured.get("device"), "cuda:1")

    def test_robust_pipeline_device_routing(self):
        """Test that the robust pipeline routes the resolved torch_dev

        to _call_propose_heads, add_mirrored_proposals, refine_clipped_proposals,
        and rescue_small_heads consistently.
        """
        buf = io.BytesIO()
        Image.new("RGB", (320, 320), color="white").save(buf, format="JPEG")
        raw_image = buf.getvalue()

        test_cases = [
            ("1", False, "cuda:1"),
            (None, True, "cuda"),
            (None, False, "cpu"),
            ("cpu", True, "cpu"),
        ]

        for configured_dev, cuda_avail, expected_dev in test_cases:
            recorded = {}

            def fake_call_propose_heads(model, picture, conf, dev_arg, **kwargs):
                recorded["_call_propose_heads"] = dev_arg
                return []

            def fake_add_mirrored(model, picture, initial_proposals, device=None, **kwargs):
                recorded["add_mirrored_proposals"] = device
                return []

            def fake_refine_clipped(model, picture, mirrored_proposals, device=None, **kwargs):
                recorded["refine_clipped_proposals"] = device
                return []

            def fake_rescue_small(model, picture, refined_proposals, device=None, **kwargs):
                recorded["rescue_small_heads"] = device
                return []

            fake_model = MagicMock()
            fake_box = MagicMock()
            fake_box.xyxy.cpu().tolist.return_value = []
            fake_box.cls.cpu().tolist.return_value = []
            fake_box.conf.cpu().tolist.return_value = []
            fake_model.predict.return_value = [fake_box]

            with patch("torch.cuda.is_available", return_value=cuda_avail), \
                 patch("backend.app.inference_device", return_value=configured_dev), \
                 patch("backend.app.load_model", return_value=fake_model), \
                 patch("backend.app.load_robust_resources", return_value=({"threshold": 0.5}, MagicMock(), MagicMock())), \
                 patch("backend.app._call_propose_heads", side_effect=fake_call_propose_heads), \
                 patch("backend.app.extract_proposals", return_value=[]), \
                 patch("backend.app.add_mirrored_proposals", side_effect=fake_add_mirrored), \
                 patch("backend.app.refine_clipped_proposals", side_effect=fake_refine_clipped), \
                 patch("backend.app.rescue_small_heads", side_effect=fake_rescue_small), \
                 patch("backend.app.classify_proposals", return_value=[]), \
                 patch("backend.app.associate_with_baseline", return_value=[]), \
                 patch.dict(os.environ, {"SHWD_RIDING_HELMET_GATE": "off"}):

                resp = infer(raw_image, "default", 0.5, pipeline="robust")
                self.assertIsInstance(resp, dict)
                self.assertEqual(
                    recorded.get("_call_propose_heads"),
                    expected_dev,
                    f"Failed for configured_dev={configured_dev}, cuda={cuda_avail}",
                )
                self.assertEqual(
                    recorded.get("add_mirrored_proposals"),
                    expected_dev,
                    f"Failed for configured_dev={configured_dev}, cuda={cuda_avail}",
                )
                self.assertEqual(
                    recorded.get("refine_clipped_proposals"),
                    expected_dev,
                    f"Failed for configured_dev={configured_dev}, cuda={cuda_avail}",
                )
                self.assertEqual(
                    recorded.get("rescue_small_heads"),
                    expected_dev,
                    f"Failed for configured_dev={configured_dev}, cuda={cuda_avail}",
                )

    def test_source_inspection_robust_dev_arg(self):
        """Inspect source code of backend/app.py to ensure robust dev_arg

        uses torch_dev and does not fall back to 'cpu' when device is None.
        """
        source = Path(app_module.__file__).read_text(encoding="utf-8")
        # Ensure the outdated fallback in robust pipeline has been replaced
        self.assertNotIn('dev_arg = device if device is not None else "cpu"', source)
        self.assertNotIn("dev_arg = device if device is not None else 'cpu'", source)
        self.assertIn("dev_arg = torch_dev", source)

        # Ensure _call_propose_heads uses _resolve_torch_device
        self.assertNotIn('kwargs["device"] = device if device is not None else "cpu"', source)
        self.assertNotIn("kwargs['device'] = device if device is not None else 'cpu'", source)
        self.assertIn('kwargs["device"] = _resolve_torch_device(device)', source)


if __name__ == "__main__":
    unittest.main()
