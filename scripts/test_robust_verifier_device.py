import os
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app import _ensure_verifier_device


class FakeTensor:
    def __init__(self, data=None, device="cpu"):
        self.data = data
        self.device = str(device)

    def to(self, device):
        return FakeTensor(self.data, device=str(device))


class FakeModel:
    def __init__(self, device="cpu"):
        self.device = str(device)

    def to(self, device):
        self.device = str(device)
        return self


class FakeVerifier:
    def __init__(self, device="cpu"):
        self._device = str(device)
        self._model = FakeModel(device=device)
        self._prototype = FakeTensor([1.0, 0.0], device=device)
        self._neg_prototypes = FakeTensor([0.0, 1.0], device=device)


class TestRobustVerifierDevice(unittest.TestCase):
    def test_cpu_remains_cpu(self):
        verifier = FakeVerifier(device="cpu")
        res = _ensure_verifier_device(verifier, "cpu")
        self.assertIs(res, verifier)
        self.assertEqual(verifier._device, "cpu")
        self.assertEqual(verifier._model.device, "cpu")
        self.assertEqual(verifier._prototype.device, "cpu")
        self.assertEqual(verifier._neg_prototypes.device, "cpu")

        res_upper = _ensure_verifier_device(verifier, "CPU")
        self.assertIs(res_upper, verifier)
        self.assertEqual(verifier._device, "cpu")
        self.assertEqual(verifier._model.device, "cpu")

    def test_cuda_explicit_ordinal_retained(self):
        verifier = FakeVerifier(device="cpu")
        res = _ensure_verifier_device(verifier, "cuda:1")
        self.assertIs(res, verifier)
        self.assertEqual(verifier._device, "cuda:1")
        self.assertEqual(verifier._model.device, "cuda:1")
        self.assertEqual(verifier._prototype.device, "cuda:1")
        self.assertEqual(verifier._neg_prototypes.device, "cuda:1")

    def test_numeric_mapped_to_cuda(self):
        verifier_str = FakeVerifier(device="cpu")
        _ensure_verifier_device(verifier_str, "1")
        self.assertEqual(verifier_str._device, "cuda:1")
        self.assertEqual(verifier_str._model.device, "cuda:1")
        self.assertEqual(verifier_str._prototype.device, "cuda:1")
        self.assertEqual(verifier_str._neg_prototypes.device, "cuda:1")

        verifier_int = FakeVerifier(device="cpu")
        _ensure_verifier_device(verifier_int, 1)
        self.assertEqual(verifier_int._device, "cuda:1")
        self.assertEqual(verifier_int._model.device, "cuda:1")
        self.assertEqual(verifier_int._prototype.device, "cuda:1")
        self.assertEqual(verifier_int._neg_prototypes.device, "cuda:1")

    def test_moving_prototypes_tracks_model(self):
        verifier = FakeVerifier(device="cpu")
        self.assertEqual(verifier._prototype.device, "cpu")
        self.assertEqual(verifier._neg_prototypes.device, "cpu")

        _ensure_verifier_device(verifier, "cuda:2")
        self.assertEqual(verifier._device, "cuda:2")
        self.assertEqual(verifier._model.device, "cuda:2")
        self.assertEqual(verifier._prototype.device, "cuda:2")
        self.assertEqual(verifier._neg_prototypes.device, "cuda:2")
        self.assertEqual(verifier._prototype.device, verifier._model.device)
        self.assertEqual(verifier._neg_prototypes.device, verifier._model.device)

        _ensure_verifier_device(verifier, "cpu")
        self.assertEqual(verifier._device, "cpu")
        self.assertEqual(verifier._model.device, "cpu")
        self.assertEqual(verifier._prototype.device, "cpu")
        self.assertEqual(verifier._neg_prototypes.device, "cpu")
        self.assertEqual(verifier._prototype.device, verifier._model.device)
        self.assertEqual(verifier._neg_prototypes.device, verifier._model.device)

    def test_auto_and_none_cuda_availability(self):
        with patch("torch.cuda.is_available", return_value=True):
            verifier_auto = FakeVerifier(device="cpu")
            _ensure_verifier_device(verifier_auto, "auto")
            self.assertEqual(verifier_auto._device, "cuda")

            verifier_none = FakeVerifier(device="cpu")
            _ensure_verifier_device(verifier_none, None)
            self.assertEqual(verifier_none._device, "cuda")

        with patch("torch.cuda.is_available", return_value=False):
            verifier_auto_nocuda = FakeVerifier(device="cuda:0")
            _ensure_verifier_device(verifier_auto_nocuda, "auto")
            self.assertEqual(verifier_auto_nocuda._device, "cpu")

            verifier_none_nocuda = FakeVerifier(device="cuda:0")
            _ensure_verifier_device(verifier_none_nocuda, None)
            self.assertEqual(verifier_none_nocuda._device, "cpu")

    def test_mocks_and_none_preserved(self):
        mock_verifier = MagicMock()
        res = _ensure_verifier_device(mock_verifier, "cuda:1")
        self.assertIs(res, mock_verifier)
        mock_verifier._model.to.assert_not_called()

        self.assertIsNone(_ensure_verifier_device(None, "cuda:1"))

    def test_robust_pipeline_calls_ensure_verifier_device(self):
        import inspect
        import backend.app as app_mod
        source = inspect.getsource(app_mod.infer)
        self.assertIn("_ensure_verifier_device(semantic_verifier, device)", source)


if __name__ == "__main__":
    unittest.main()
