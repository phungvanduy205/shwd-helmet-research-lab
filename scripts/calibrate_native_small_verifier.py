"""Calibrate candidate small-crop gates on VAL only, without changing serving."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from backend.helmet_verifier import load_verifier
    from backend.supervised_head import compute_binary_metrics, predict_prob

    torch.set_num_threads(4)
    output = ROOT / "runs/native_small_head_20261029_retry1"
    path = output / "val-native-small-features.pt"
    data = torch.load(path, map_location="cpu", weights_only=True)
    x, y = data["x"].float(), data["y"].tolist()
    if x.ndim != 2 or x.shape[1] != 512 or len(x) != len(y) or not torch.isfinite(x).all():
        raise ValueError("Invalid native VAL features")
    x = x / x.norm(dim=-1, keepdim=True)
    head = json.loads((output / "head.json").read_text())
    verifier = load_verifier(ROOT, config_path=ROOT / "backend/verifier/riding-candidate.json")
    with torch.inference_mode():
        positive = (x @ verifier._prototype.T).squeeze(-1)
        margins = positive[:, None] - x @ verifier._neg_prototypes.T
    hardhat = torch.tensor(y) == 0
    # Fixed 1% per-gate lower quantile preserves small VAL hardhat evidence.
    floor = float(torch.quantile(positive[hardhat], .01))
    margin = float(torch.quantile(margins[hardhat].min(dim=1).values, .01))
    category_thresholds = {name: float(torch.quantile(margins[hardhat, verifier.negative_categories.index(name)], .01)) for name in verifier.category_thresholds}
    probability = predict_prob(x, head["coefficients"], head["bias"])
    labels_before = [0 if p >= head["threshold"] else 1 for p in probability]
    accepted = (positive >= floor) & (margins.min(dim=1).values >= margin)
    for name, threshold in category_thresholds.items():
        accepted &= margins[:, verifier.negative_categories.index(name)] >= threshold
    labels_after = [0 if base == 0 and bool(gate) else 1 for base, gate in zip(labels_before, accepted)]
    report = {"scope": "native-small VAL crop calibration only; not independent Test or detector mAP; inactive candidate", "protocol": "val-hardhat-lower-quantile-0.01-v1", "featureSha256": hashlib.sha256(path.read_bytes()).hexdigest(), "headSha256": hashlib.sha256((output / "head.json").read_bytes()).hexdigest(), "positiveFloor": floor, "marginThreshold": margin, "categoryThresholds": category_thresholds, "classifierThreshold": head["threshold"], "beforeGate": compute_binary_metrics(y, labels_before), "afterGate": compute_binary_metrics(y, labels_after)}
    (output / "small-verifier-calibration.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
