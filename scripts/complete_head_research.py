"""Orchestrate head research completion: wait for training, evaluate, gate, and report."""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "datasets" / "shwd_9000_v6"


def file_sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    h = sha256()
    with path.open("rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    for _ in range(40):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.1)
    os.replace(tmp, path)


def run_cmd(cmd: list[str], log_path: Path, env: dict[str, str] | None = None) -> None:
    with log_path.open("a", encoding="utf-8") as f:
        f.write(f"\n[{datetime.now(timezone.utc).isoformat()}] RUN: {' '.join(cmd)}\n")
        f.flush()
        subprocess.run(cmd, cwd=ROOT, check=True, stdout=f, stderr=subprocess.STDOUT, env=env)


def run_node_report(node_arg: str, log_path: Path) -> None:
    node_exe = Path(node_arg).resolve()
    if not node_exe.is_file():
        raise FileNotFoundError(f"Node executable missing: {node_exe}")
    node_bin = str(node_exe)
    node_dirs = []
    if len(node_exe.parents) > 1 and (node_exe.parents[1] / "node_modules").is_dir():
        node_dirs.append(str(node_exe.parents[1] / "node_modules"))
    if (ROOT / "node_modules").is_dir():
        node_dirs.append(str(ROOT / "node_modules"))
    env = dict(os.environ)
    if node_dirs:
        env["NODE_PATH"] = os.pathsep.join(node_dirs)
    cmd = [node_bin, str(ROOT / "scripts" / "report_head_cascade.cjs")]
    run_cmd(cmd, log_path, env=env)


def is_finite(v: Any) -> bool:
    return not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v)


def is_count(value):
    return is_finite(value) and value >= 0 and int(value) == value


def evaluate_gates(eval1_sum: dict[str, Any], eval2_sum: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    e1_pass, e1_gates, models_e1 = True, {}, eval1_sum.get("models", {})
    for k in ("yolov8", "yolo11"):
        base_t = models_e1.get(k, {}).get("baseline", {}).get("totals", {})
        new_t = models_e1.get(k, {}).get("new_nc1_cascade", {}).get("totals", {})
        m_res = {}
        for m in ("loc_recall", "loc_precision", "r_0", "r_1"):
            obs, base = new_t.get(m), base_t.get(m)
            ok = (is_finite(obs) and is_finite(base) and 0 <= obs <= 1
                  and 0 <= base <= 1 and obs >= base - 0.02 - 1e-12)
            m_res[m] = {"passed": ok, "observed": obs, "baseline": base, "threshold": -0.02}
            if not ok:
                e1_pass = False
        obs_f, base_f = new_t.get("total_false_hardhat"), base_t.get("total_false_hardhat")
        ok_f = is_count(obs_f) and is_count(base_f) and (obs_f <= base_f)
        m_res["total_false_hardhat"] = {"passed": ok_f, "observed": obs_f, "baseline": base_f, "condition": "<= baseline"}
        if not ok_f:
            e1_pass = False
        e1_gates[k] = m_res

    e2_pass, e2_gates, e2_models = True, {}, eval2_sum.get("head_detectors_nc1") or {}
    for k in ("yolov8", "yolo11"):
        m = e2_models.get(k, {}).get("matching", {})
        gt, corr, fhh, unm = m.get("gt_count"), m.get("matched_correct_labels"), m.get("false_hardhat_count"), m.get("unmatched_count")
        gt_ok = is_count(gt) and gt > 0
        min_corr = math.ceil(0.8 * gt) if gt_ok else None
        corr_ok = gt_ok and is_count(corr) and min_corr <= corr <= gt
        fhh_ok, unm_ok = is_count(fhh) and fhh == 0, is_count(unm) and unm == 0
        if not (gt_ok and corr_ok and fhh_ok and unm_ok):
            e2_pass = False
        e2_gates[k] = {
            "gt_count": {"passed": gt_ok, "observed": gt, "condition": "> 0"},
            "matched_correct_labels": {"passed": corr_ok, "observed": corr, "min_required": min_corr},
            "false_hardhat_count": {"passed": fhh_ok, "observed": fhh, "expected": 0},
            "unmatched_count": {"passed": unm_ok, "observed": unm, "expected": 0},
        }

    return (e1_pass and e2_pass), {
        "eval1_singlepass": {"passed": e1_pass, "models": e1_gates},
        "eval2_tiled_incident": {"passed": e2_pass, "models": e2_gates},
    }


def wait_for_training(train_dir: Path, poll: int, timeout: int, out_dir: Path) -> None:
    prog_path, t0 = train_dir / "progress.json", time.monotonic()
    v8_pt, v11_pt = train_dir / "yolov8/weights/best.pt", train_dir / "yolo11/weights/best.pt"
    v8_s, v11_s = train_dir / "yolov8/summary.json", train_dir / "yolo11/summary.json"
    print(f"Waiting for training in {train_dir} (poll={poll}s, timeout={timeout}s)...", flush=True)
    while True:
        if time.monotonic() - t0 > timeout:
            raise TimeoutError(f"Training wait timed out after {timeout} seconds")
        if not prog_path.is_file():
            print(f"Warning: {prog_path} missing, waiting...", flush=True)
            time.sleep(poll)
            continue
        try:
            pdata = json.loads(prog_path.read_text(encoding="utf-8"))
            if not isinstance(pdata, dict):
                raise ValueError('Progress must be a JSON object')
        except Exception as exc:
            print(f"Warning: error reading progress.json ({exc}), waiting...", flush=True)
            time.sleep(poll)
            continue
        st = pdata.get("state")
        atomic_json(out_dir / "status.json", {
            "status": "waiting_training", "trainingState": st, "trainingModel": pdata.get("model"),
            "epoch": pdata.get("epoch"), "totalEpochs": pdata.get("total"), "updatedAt": datetime.now(timezone.utc).isoformat(),
        })
        if st == "failed":
            raise RuntimeError(f"Training reported failed: {pdata.get('error')}")
        if st == "completed":
            if v8_pt.is_file() and v11_pt.is_file() and v8_s.is_file() and v11_s.is_file():
                print(f"Training complete and checkpoints verified at {datetime.now(timezone.utc).isoformat()}", flush=True)
                return
            print("Completed state recorded, waiting for checkpoints/summaries to settle...", flush=True)
        time.sleep(poll)


def main() -> None:
    parser = argparse.ArgumentParser(description="Orchestrate head research completion, evaluation, and gating.")
    parser.add_argument("--training", type=Path, default=ROOT / "runs" / "head_localization_v6_20261022")
    parser.add_argument("--head", type=Path, default=ROOT / "runs" / "supervised_head_colour_v6_20261022" / "head.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "head_research_completion_v6_20261022")
    parser.add_argument("--poll", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument("--node", type=str, default=r"C:/Users/DUY/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe")
    args = parser.parse_args()
    if not 1 <= args.poll <= 60 or args.timeout < 1:
        parser.error('--poll must be 1..60 seconds and --timeout must be positive')

    train_dir = (ROOT / args.training).resolve() if not args.training.is_absolute() else args.training.resolve()
    head_file = (ROOT / args.head).resolve() if not args.head.is_absolute() else args.head.resolve()
    out_dir = (ROOT / args.output).resolve() if not args.output.is_absolute() else args.output.resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output directory: {out_dir}")
    for source in (DEFAULT_DATASET.resolve(), train_dir, head_file.parent):
        if out_dir == source or source in out_dir.parents or out_dir in source.parents:
            raise ValueError(f'Output overlaps a protected source: {source}')
    out_dir.mkdir(parents=True, exist_ok=False)

    log_path = out_dir / "workflow.log"
    created_at = datetime.now(timezone.utc).isoformat()
    status, reason, gate_pass, test_skipped_reason = "failed", "Initialization", False, None
    gates_diagnostics: dict[str, Any] = {}
    phase_paths: dict[str, Any] = {"training": str(train_dir), "output": str(out_dir)}
    digests = {}

    try:
        wait_for_training(train_dir, args.poll, args.timeout, out_dir)

        v8_best = train_dir / "yolov8" / "weights" / "best.pt"
        v11_best = train_dir / "yolo11" / "weights" / "best.pt"
        ds_manifest = DEFAULT_DATASET / "manifest.json"
        ds_csv = DEFAULT_DATASET / "reports" / "split_manifest.csv"

        digests = {
            "head_classifier_sha256": file_sha256(head_file),
            "yolov8_best_sha256": file_sha256(v8_best),
            "yolo11_best_sha256": file_sha256(v11_best),
            "dataset_manifest_sha256": file_sha256(ds_manifest),
            "split_manifest_csv_sha256": file_sha256(ds_csv),
        }
        if not all(digests.values()):
            raise ValueError('A required source artifact is missing')
        classifier = json.loads(head_file.read_text(encoding='utf-8'))
        if (classifier.get('dataset_manifest_sha256') != digests['dataset_manifest_sha256']
                or classifier.get('source_manifest_sha256') != digests['split_manifest_csv_sha256']):
            raise ValueError('Classifier provenance does not match the frozen dataset')
        for key, checkpoint in (('yolov8', v8_best), ('yolo11', v11_best)):
            metadata = json.loads((train_dir / key / 'summary.json').read_text(encoding='utf-8'))
            if (metadata.get('nc') != 1 or metadata.get('bestWeightsSha256') != file_sha256(checkpoint)
                    or metadata.get('datasetManifestSha256') != digests['split_manifest_csv_sha256']):
                raise ValueError(f'Training checkpoint provenance mismatch: {key}')

        eval1_val_dir = ROOT / "runs" / "head_full_val_v6_20261022"
        phase_paths["eval1_val"] = str(eval1_val_dir)
        atomic_json(out_dir / "status.json", {"status": "evaluating_validation", "updatedAt": datetime.now(timezone.utc).isoformat()})
        run_cmd([
            sys.executable, str(ROOT / "scripts" / "evaluate_head_detectors.py"),
            "--head", str(head_file), "--output", str(eval1_val_dir),
            "--weights-v8", str(v8_best), "--weights-v11", str(v11_best),
            "--split", "val", "--limit", "64", "--device", "cpu",
        ], log_path)

        eval2_cas_dir = ROOT / "runs" / "head_cascade_final_v6_20261022"
        phase_paths["eval2_cascade"] = str(eval2_cas_dir)
        atomic_json(out_dir / "status.json", {"status": "evaluating_cascade", "updatedAt": datetime.now(timezone.utc).isoformat()})
        run_cmd([
            sys.executable, str(ROOT / "scripts" / "evaluate_head_cascade.py"),
            "--head", str(head_file), "--output", str(eval2_cas_dir),
            "--head-detectors", str(train_dir), "--device", "cpu", "--limit", "0",
        ], log_path)

        val_sum = json.loads((eval1_val_dir / "summary.json").read_text(encoding="utf-8"))
        cas_sum = json.loads((eval2_cas_dir / "summary.json").read_text(encoding="utf-8"))
        gate_pass, gates_diagnostics = evaluate_gates(val_sum, cas_sum)

        if gate_pass:
            eval1_test_dir = ROOT / "runs" / "head_full_test_v6_20261022"
            phase_paths["eval1_test"] = str(eval1_test_dir)
            atomic_json(out_dir / "status.json", {"status": "evaluating_test", "updatedAt": datetime.now(timezone.utc).isoformat()})
            run_cmd([
                sys.executable, str(ROOT / "scripts" / "evaluate_head_detectors.py"),
                "--head", str(head_file), "--output", str(eval1_test_dir),
                "--weights-v8", str(v8_best), "--weights-v11", str(v11_best),
                "--split", "test", "--limit", "0", "--device", "cpu",
            ], log_path)
            phase_paths["test_summary"] = str(eval1_test_dir / "summary.json")
            status, reason = "evaluated", "All validation and regression gates passed; test evaluated locally."
        else:
            status = "rejected"
            test_skipped_reason = "One or more gating thresholds failed; test split evaluation withheld."
            reason = test_skipped_reason

        # Source integrity post-check to ensure no files were altered
        for p, expected_sha, name in (
            (head_file, digests["head_classifier_sha256"], "head_classifier"),
            (v8_best, digests["yolov8_best_sha256"], "yolov8_best"),
            (v11_best, digests["yolo11_best_sha256"], "yolo11_best"),
            (ds_manifest, digests["dataset_manifest_sha256"], "dataset_manifest"),
            (ds_csv, digests["split_manifest_csv_sha256"], "split_manifest_csv"),
        ):
            if file_sha256(p) != expected_sha:
                raise RuntimeError(f"Source integrity violation: {name} altered during evaluation")

        summary = {
            "createdAt": created_at,
            "updatedAt": datetime.now(timezone.utc).isoformat(),
            "status": status,
            "state": status,
            "servingActivated": False,
            "gatePass": gate_pass,
            "reason": reason,
            "testSkippedReason": test_skipped_reason,
            "protocol": {
                "eval1_val": "evaluate_head_detectors.py single-pass 640 val limit=64 cpu",
                "eval2_incident": "evaluate_head_cascade.py tiled 960 incident development case cpu",
                "eval1_test": "evaluate_head_detectors.py single-pass 640 test limit=0 cpu",
            },
            "digests": digests,
            "checks": {"training_completed": True, "checkpoints_exist": True, "hashes_unchanged": True},
            "phaseOutputPaths": phase_paths,
            "gates": gates_diagnostics,
            "reportGenerated": False,
        }
        atomic_json(out_dir / "summary.json", summary)
        atomic_json(out_dir / "status.json", {"status": status, "servingActivated": False, "updatedAt": datetime.now(timezone.utc).isoformat()})
        run_node_report(args.node, log_path)
        summary['reportGenerated'] = True
        atomic_json(out_dir / 'summary.json', summary)

    except Exception as exc:
        print(f"Pipeline error: {exc}", file=sys.stderr)
        fail_summary = {
            "createdAt": created_at,
            "updatedAt": datetime.now(timezone.utc).isoformat(),
            "status": "failed",
            "state": "failed",
            "servingActivated": False,
            "gatePass": False,
            "reason": str(exc),
            "testSkippedReason": test_skipped_reason or str(exc),
            "phaseOutputPaths": phase_paths,
            "gates": gates_diagnostics,
            "digests": digests,
            "reportGenerated": False,
        }
        atomic_json(out_dir / "summary.json", fail_summary)
        atomic_json(out_dir / "status.json", {"status": "failed", "error": str(exc), "servingActivated": False, "updatedAt": datetime.now(timezone.utc).isoformat()})
        try:
            run_node_report(args.node, log_path)
        except Exception as r_err:
            print(f"Report script error on failure: {r_err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
