"""Wait for the authorized YOLO11 resume, then evaluate a frozen best checkpoint."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_quality_report import atomic_json, build, digest, read
from scripts.full_workflow import acquire_gpu_workflow


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-for-baseline", action="store_true")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    state = ROOT / "runs/quality/evaluation-status.json"
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2"}

    def status(phase, **extra):
        atomic_json(state, {"phase": phase, "device": args.device, "autoactivation": False, **extra})

    def execute(script, *values):
        print("Running", script, *map(str, values), flush=True)
        subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / script), *map(str, values)], cwd=ROOT, env=env, check=True)

    def details(folder, split, sha):
        output = ROOT / "runs/quality_details" / f"{folder.name}-{split}"
        source = folder / f"evaluation_{split}/predictions.json"
        if output.is_dir():
            saved = read(output / "details.json")
            if saved["weightsSha256"] != sha or saved["predictionsSha256"] != digest(source):
                raise ValueError("Existing details belong to different evidence")
            return
        values = ["--dataset", ROOT / "datasets/shwd_yolo_v1", "--predictions", source,
                  "--split", split, "--output", output, "--weights-sha256", sha]
        if split == "test":
            values += ["--calibration", ROOT / "runs/quality_details" / f"{folder.name}-val/calibration.json"]
        execute("detection_details.py", *values)

    lease = None
    try:
        # Existing YOLOv8 predictions allow evaluation without competing for the GPU.
        v8 = ROOT / "runs/yolov8n_shwd_full_20261019"
        v8sha = digest(v8 / "weights/best.pt")
        for split in ("val", "test"):
            provenance = read(v8 / f"metrics-{split}.json")["provenance"]
            if provenance["weightsSha256"] != v8sha:
                raise ValueError("YOLOv8 cached predictions checkpoint mismatch")
            status("cached_evaluation", model="YOLOv8", split=split)
            details(v8, split, v8sha)
            build(word=True)
        if not args.wait_for_baseline:
            status("cached_completed")
            return
        resume = ROOT / "docs/model-quality/yolo11_baseline_resume_20261021"
        while True:
            training = read(resume / "status.json")
            if training["phase"] == "failed":
                raise RuntimeError("Baseline training failed; no checkpoint was substituted")
            if training["phase"] == "completed":
                break
            status("waiting_for_training", completedEpochs=training.get("epoch"), targetEpochs=100)
            time.sleep(15)
        result = read(resume / "result.json")
        if result["completed_epochs"] != 100 or not result["original70rows_preserved"]:
            raise ValueError("Expected the completed, verified 100-epoch baseline")
        if args.device != "cpu":
            for _ in range(12):
                try:
                    lease = acquire_gpu_workflow()
                    break
                except (OSError, RuntimeError, SystemExit):
                    time.sleep(5)
            if lease is None:
                raise RuntimeError("GPU workflow is still occupied")
        original = ROOT / "runs/yolo11n_shwd_full_20261019"
        folder = ROOT / "runs/quality_yolo11_100_20261021"
        sha = digest(original / "weights/best.pt")
        if sha != result["best_sha256"]:
            raise ValueError("Completed best checkpoint changed")
        if folder.exists():
            if not (folder / "shwd-run.json").is_file() or digest(folder / "weights/best.pt") != sha:
                raise ValueError("Incomplete or conflicting evaluation snapshot")
        else:
            (folder / "weights").mkdir(parents=True)
            shutil.copy2(original / "weights/best.pt", folder / "weights/best.pt")
            shutil.copy2(original / "results.csv", folder / "results.csv")
            config = read(original / "shwd-run.json")
            config.update(completed=True, epochsCompleted=100, epochs=100,
                          sourceRun=original.name, sourceResumeResult=str(resume.relative_to(ROOT)) + "/result.json")
            atomic_json(folder / "shwd-run.json", config)
        for split in ("val", "test"):
            status("evaluation", model="YOLO11", split=split)
            if not (folder / f"metrics-{split}.json").is_file():
                execute("evaluate.py", "--run", folder, "--split", split, "--device", args.device, "--disable-cudnn")
            details(folder, split, sha)
            build(word=True)
        status("completed", bestSha256=sha, report="/api/quality", targetsGuaranteed=False)
    except BaseException as exc:
        status("failed", error=str(exc))
        raise
    finally:
        if lease is not None:
            lease.close()


if __name__ == "__main__":
    main()
