"""Record semantic context evidence on development images without tuning weights."""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import torch
    from PIL import Image
    from backend.helmet_verifier import load_verifier

    torch.set_num_threads(4)
    directory = ROOT / "docs/model-quality/construction-regression-20261029"
    source = json.loads((directory / "reviewed-http-regression.json").read_text())
    verifier = load_verifier(ROOT, config_path=ROOT / "backend/verifier/riding-candidate.json")
    report = {"scope": "development crop diagnostics only", "rows": []}
    for row in source["rows"]:
        if row["case"] not in ("two-white-hardhats", "motorcycle"):
            continue
        image = Image.open(ROOT / row["input"]).convert("RGB")
        detections = [copy.deepcopy(d) for d in row["response"]["detections"] if d.get("rawClassId") == 0]
        for detection in detections:
            detection["classId"] = 0
        for context in (0, .25, .45, .65):
            local = copy.copy(verifier)
            local.crop_expansion = context
            for result in local.verify(image, detections):
                record = {"case": row["case"], "model": row["model"], "box": result["box"], "context": context, "classification": result["classId"], "verification": result.get("verification")}
                report["rows"].append(record)
    (directory / "candidate-context-gates.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    for row in report["rows"]:
        print(row["case"], row["model"], [round(v) for v in row["box"]], row["context"], row["classification"], row["verification"].get("categoryMargins"), flush=True)


if __name__ == "__main__":
    main()
