"""Final gate: measured artifacts and actual registered-model image inference."""
import argparse
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=Path, nargs="+", required=True)
    args = parser.parse_args()
    node = shutil.which("node") or str(Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe")
    frontend = ROOT / "frontend"
    for command in ([node, str(frontend / "node_modules/typescript/bin/tsc")],
                    [node, str(frontend / "node_modules/vite/bin/vite.js"), "build"]):
        subprocess.run(command, cwd=frontend, check=True)
    subprocess.run([sys.executable, "-X", "utf8", "-m", "unittest", "backend.test_app", "scripts.test_analysis", "-v"], cwd=ROOT, check=True)
    from fastapi.testclient import TestClient
    from backend.app import app
    from backend.dataset import get_dataset_root
    selected_dataset = get_dataset_root().resolve()
    client = TestClient(app)
    health = client.get("/api/health").json()
    checks = []
    for run in args.runs:
        config = json.loads((run / "shwd-run.json").read_text(encoding="utf-8"))
        key = config["model"]
        if not health["models"][key]["ready"]:
            raise RuntimeError(f"Registered weights not ready: {key}")
        for split in ("train", "val", "test"):
            metrics = json.loads((run / f"metrics-{split}.json").read_text(encoding="utf-8"))["runs"][0]
            if any(value is None for value in metrics["metrics"].values()):
                raise ValueError(f"Missing measurements: {key}/{split}")
        predictions = json.loads((run / "error-analysis/predictions.json").read_text(encoding="utf-8"))
        selected = []
        for class_id in (0, 1):
            row = next((item for item in predictions if any(box["classId"] == class_id for box in item["groundTruth"])), None)
            if not row:
                raise ValueError("No test example for required class")
            if row["image"] not in selected:
                selected.append(row["image"])
        for name in selected:
            path = selected_dataset / "images/test" / name
            response = client.post(f"/api/predict?model={key}&confidence=0.35", files={"file": (name, path.read_bytes(), "image/jpeg")})
            if response.status_code != 200:
                raise RuntimeError(f"Actual inference failed: {key}: {response.text}")
            result = response.json()
            if result["counts"]["hat"] + result["counts"]["person"] != len(result["detections"]):
                raise ValueError("Prediction count contract mismatch")
            checks.append({"model": key, "testImage": name, "counts": result["counts"], "latencyMs": result["latencyMs"]})
    documents = [ROOT / "runs/reports" / name for name in ("bao-cao-thuc-nghiem.docx", "du-lieu-dien-docx.docx")]
    for document in documents:
        with zipfile.ZipFile(document) as archive:
            if archive.testzip() is not None or "word/document.xml" not in archive.namelist():
                raise ValueError("Report is not a valid DOCX archive")
            from xml.etree import ElementTree
            ElementTree.fromstring(archive.read("word/document.xml"))
    result = {"passed": True, "health": health, "actualInferences": checks,
              "reports": list(map(str, documents)), "limits": "Real webcam and independent real-world safety validation require user scene; not exercised by this gate"}
    (ROOT / "docs/completion-verification.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
