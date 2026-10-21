"""Wait for the authorized YOLO11 resume, then evaluate a frozen best checkpoint."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.build_quality_report import atomic_json, build, digest, read
from scripts.full_workflow import acquire_gpu_workflow


def is_relative_to(path: Path, base: Path) -> bool:
    try:
        path.resolve().relative_to(base.resolve())
        return True
    except (ValueError, RuntimeError):
        return False


def reconstruct_metadata_from_args(
    original: Path,
    resume_result: dict,
    resume_result_path: Path = None,
    root: Path = ROOT,
) -> dict:
    args_yaml = original / "args.yaml"
    if not args_yaml.is_file():
        raise FileNotFoundError(f"Missing args.yaml in {original}")

    raw_args = yaml.safe_load(args_yaml.read_text(encoding="utf-8"))
    if not isinstance(raw_args, dict):
        raise ValueError(f"Invalid args.yaml format in {args_yaml}")

    # Validate task detect
    task = raw_args.get("task")
    if task != "detect":
        raise ValueError(f"Expected task 'detect' in args.yaml, got '{task}'")

    # Validate data resolves to ROOT/datasets/shwd_yolo_v1/data.yaml
    expected_data = (root / "datasets/shwd_yolo_v1/data.yaml").resolve()
    data_raw = raw_args.get("data")
    if not data_raw:
        raise ValueError("args.yaml missing 'data' setting")
    data_path = Path(data_raw)
    if not data_path.is_absolute():
        data_path = (root / data_path).resolve()
    else:
        data_path = data_path.resolve()

    if data_path.is_file() and expected_data.is_file():
        try:
            is_same_data = os.path.samefile(data_path, expected_data)
        except OSError:
            is_same_data = False
    else:
        is_same_data = (str(data_path).lower() == str(expected_data).lower())

    if not is_same_data:
        raise ValueError(f"Dataset path '{data_path}' does not resolve to '{expected_data}'")

    # Validate expected model family YOLO11, variant n inferred from source run name verified
    source_name = raw_args.get("name") or original.name
    if raw_args.get("name") and raw_args.get("name") != original.name:
        raise ValueError(f"Run name in args.yaml '{raw_args.get('name')}' does not match directory '{original.name}'")

    match = re.match(r"^(yolo11)([nsmlx])(?:[_-].*)?$", source_name, re.IGNORECASE)
    if not match:
        raise ValueError(f"Source run name '{source_name}' does not match expected YOLO11 naming convention")
    model_family = match.group(1).lower()
    variant = match.group(2).lower()
    if model_family != "yolo11":
        raise ValueError(f"Expected model family 'yolo11', inferred '{model_family}'")
    if variant != "n":
        raise ValueError(f"Expected variant 'n', inferred '{variant}'")

    raw_model = str(raw_args.get("model", "")).lower()
    if "yolov8" in raw_model:
        raise ValueError(f"Conflicting model specification in args.yaml: {raw_model}")

    # Validate real args: imgsz, batch, seed
    imgsz = raw_args.get("imgsz")
    if type(imgsz) is not int or imgsz <= 0:
        raise ValueError(f"Expected positive integer imgsz in args.yaml, got {imgsz!r}")

    batch = raw_args.get("batch")
    if type(batch) is not int or batch <= 0:
        raise ValueError(f"Expected positive integer batch in args.yaml, got {batch!r}")

    seed = raw_args.get("seed")
    if type(seed) is not int:
        raise ValueError(f"Expected integer seed in args.yaml, got {seed!r}")

    # Validate checkpoint and resume result
    best_pt = original / "weights/best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Missing best.pt in {original / 'weights'}")
    sha = digest(best_pt)

    if resume_result.get("completed_epochs") != 100:
        raise ValueError(f"Expected completed_epochs=100, got {resume_result.get('completed_epochs')}")
    if resume_result.get("original70rows_preserved") is not True:
        raise ValueError("Expected original70rows_preserved=True in resume result")
    if resume_result.get("best_sha256") != sha:
        raise ValueError(f"Resume result best_sha256 '{resume_result.get('best_sha256')}' does not match best.pt sha '{sha}'")

    # Validate results.csv history
    csv_path = original / "results.csv"
    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing results.csv in {original}")
    epochs = []
    with csv_path.open(encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            ep_val = row.get("epoch")
            if ep_val is not None and ep_val.strip().isdigit():
                epochs.append(int(ep_val.strip()))
    if epochs != list(range(1, 101)):
        raise ValueError(f"Expected results.csv with exactly 100 completed epochs, found max epoch {max(epochs) if epochs else 0} with {len(epochs)} rows")

    resume_rel = None
    if resume_result_path:
        if is_relative_to(resume_result_path, root):
            resume_rel = str(resume_result_path.resolve().relative_to(root.resolve())).replace("\\", "/")
        else:
            resume_rel = str(resume_result_path).replace("\\", "/")

    args_rel = None
    if is_relative_to(args_yaml, root):
        args_rel = str(args_yaml.resolve().relative_to(root.resolve())).replace("\\", "/")
    else:
        args_rel = str(args_yaml).replace("\\", "/")

    manifest = {
        "model": "yolo11",
        "variant": "n",
        "epochs": int(raw_args.get("epochs", 100)),
        "batch": batch,
        "imgsz": imgsz,
        "device": str(raw_args.get("device", "0")),
        "name": source_name,
        "workers": int(raw_args.get("workers", 0)),
        "resume": raw_args.get("resume", False),
        "seed": seed,
        "dataset": "SHWD",
        "split": str(raw_args.get("split", "train")),
        "weights": "weights/best.pt",
        "completed": True,
        "epochsCompleted": 100,
        "sourceRun": original.name,
        "sourceResumeResult": resume_rel,
        "trainingSettings": raw_args,
        "provenance": {
            "metadataReconstructedFrom": args_rel,
            "sourceResumeResult": resume_rel,
            "sourceRun": original.name,
            "bestSha256": sha,
            "completedEpochs": 100,
            "original70rowsPreserved": True,
            "reconstructionReason": "Historical run lacks shwd-run.json; metadata reconstructed from verified args.yaml and baseline resume result",
        },
    }
    return manifest


def load_or_reconstruct_manifest(
    original: Path,
    resume_result: dict,
    resume_result_path: Path = None,
    root: Path = ROOT,
) -> dict:
    manifest_path = original / "shwd-run.json"
    resume_rel = None
    if resume_result_path:
        if is_relative_to(resume_result_path, root):
            resume_rel = str(resume_result_path.resolve().relative_to(root.resolve())).replace("\\", "/")
        else:
            resume_rel = str(resume_result_path).replace("\\", "/")

    if manifest_path.is_file():
        config = read(manifest_path)
        config.update(
            completed=True,
            epochsCompleted=100,
            epochs=100,
            sourceRun=original.name,
            sourceResumeResult=resume_rel,
        )
        return config

    return reconstruct_metadata_from_args(
        original=original,
        resume_result=resume_result,
        resume_result_path=resume_result_path,
        root=root,
    )


def recover_or_create_snapshot(
    original: Path,
    folder: Path,
    manifest: dict,
    expected_sha: str = None,
) -> Path:
    orig_best = original / "weights/best.pt"
    orig_csv = original / "results.csv"
    if not orig_best.is_file():
        raise FileNotFoundError(f"Missing original checkpoint: {orig_best}")
    if not orig_csv.is_file():
        raise FileNotFoundError(f"Missing original results.csv: {orig_csv}")

    orig_best_sha = digest(orig_best)
    if expected_sha is not None and expected_sha != orig_best_sha:
        raise ValueError("Original checkpoint changed from expected digest")
    orig_csv_sha = digest(orig_csv)

    target_best = folder / "weights/best.pt"
    target_csv = folder / "results.csv"
    target_manifest = folder / "shwd-run.json"

    if folder.exists():
        # Validate existing files for conflicting evidence; never overwrite checkpoint or manifest from different evidence
        if target_best.exists():
            if not target_best.is_file():
                raise ValueError(f"Conflicting checkpoint path is not a file: {target_best}")
            if digest(target_best) != orig_best_sha:
                raise ValueError(f"Conflicting checkpoint digest in {target_best} (expected {orig_best_sha})")

        if target_csv.exists():
            if not target_csv.is_file():
                raise ValueError(f"Conflicting results.csv path is not a file: {target_csv}")
            if digest(target_csv) != orig_csv_sha:
                raise ValueError(f"Conflicting results.csv digest in {target_csv} (expected {orig_csv_sha})")

        if target_manifest.is_file():
            # Check existing manifest consistency for idempotent reuse
            existing_manifest = read(target_manifest)
            if (not target_best.is_file() or
                digest(target_best) != orig_best_sha or
                not target_csv.is_file() or
                digest(target_csv) != orig_csv_sha or
                not existing_manifest.get("completed") or
                existing_manifest.get("dataset") != "SHWD" or
                existing_manifest.get("model") != manifest.get("model") or
                existing_manifest.get("variant") != manifest.get("variant") or
                existing_manifest.get("epochsCompleted") != manifest.get("epochsCompleted") or
                any(existing_manifest.get(key) != manifest.get(key)
                    for key in ("imgsz", "batch", "seed", "sourceRun"))):
                raise ValueError(f"Existing snapshot in {folder} conflicts with expected evidence")
            return folder
        elif target_manifest.exists():
            raise ValueError(f"Manifest path {target_manifest} exists but is not a file")

        # Incomplete folder recovery: best.pt and results.csv (if present) were already verified above
        (folder / "weights").mkdir(parents=True, exist_ok=True)
        if not target_best.is_file():
            shutil.copy2(orig_best, target_best)
        if not target_csv.is_file():
            shutil.copy2(orig_csv, target_csv)
        atomic_json(target_manifest, manifest)
        return folder

    # Publish the manifest only after both evidence files are copied
    (folder / "weights").mkdir(parents=True, exist_ok=True)
    shutil.copy2(orig_best, target_best)
    shutil.copy2(orig_csv, target_csv)
    atomic_json(target_manifest, manifest)
    return folder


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
        manifest = load_or_reconstruct_manifest(
            original=original,
            resume_result=result,
            resume_result_path=resume / "result.json",
            root=ROOT,
        )
        recover_or_create_snapshot(
            original=original,
            folder=folder,
            manifest=manifest,
            expected_sha=sha,
        )
        for split in ("val", "test"):
            status("evaluation", model="YOLO11", split=split)
            if not (folder / f"metrics-{split}.json").is_file():
                execute("evaluate.py", "--run", folder, "--split", split, "--device", args.device, "--disable-cudnn")
            details(folder, split, sha)
            build(word=True)
        execute("publish_results.py", "--runs", v8, folder)
        status("completed", bestSha256=sha, report="/api/quality", targetsGuaranteed=False)
    except BaseException as exc:
        status("failed", error=str(exc))
        raise
    finally:
        if lease is not None:
            lease.close()


if __name__ == "__main__":
    main()
