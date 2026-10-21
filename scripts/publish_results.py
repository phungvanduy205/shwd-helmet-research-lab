"""Publish only completed, evaluated local experiments; preserve imported browser results."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_workflow import atomic_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    runs, models = [], []
    for path in args.runs:
        run = path.resolve()
        manifest = run / "shwd-run.json"
        if not manifest.is_file():
            continue
        config = json.loads(manifest.read_text(encoding="utf-8"))
        if not config.get("completed") or config.get("dataset") != "SHWD":
            raise ValueError(f"Run is not completed SHWD training: {run.name}")
        digest = hashlib.sha256((run / "weights/best.pt").read_bytes()).hexdigest()
        for split in ("train", "val", "test"):
            source = run / f"metrics-{split}.json"
            if not source.is_file():
                continue
            payload = json.loads(source.read_text(encoding="utf-8"))
            if payload["provenance"]["weightsSha256"] != digest:
                raise ValueError(f"Metrics do not belong to current weights: {source}")
            runs.extend(payload["runs"])
        summary_path = run / "error-analysis/summary.json"
        models.append({"run": run.name, "config": config, "sha256": digest,
                       "analysis": json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else None})
    atomic_json(ROOT / "runs/published/results.json", {"version": 1, "runs": runs, "models": models})
    print(f"Published {len(runs)} measured splits from {len(models)} completed model(s)")


if __name__ == "__main__":
    main()
