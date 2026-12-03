"""Matched real HTTP guard ablation on the unchanged, fully catalogued Val split."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from scripts.evaluate_smallhead_pilot_val import resolve_val_catalog, write
from scripts.render_smallhead_expansion_review import sha
from scripts.score_frozen_predictions import score_cache
from scripts.summarize_v11_cached_predictions import load_and_validate_manifest, load_and_validate_val_ground_truth

ROOT = Path(__file__).resolve().parents[1]


def validate_resume_source_policy(previous: dict, preserve_proposal_source: bool) -> None:
    """Reject resuming a journal under a different source-preservation policy."""
    modes = previous.get("modes", {}) if isinstance(previous, dict) else {}
    for mode in modes.values():
        overrides = mode.get("effectiveOverrides", {}) if isinstance(mode, dict) else {}
        actual = overrides.get("SHWD_PRESERVE_PROPOSAL_SOURCE", "off") == "on"
        if actual != preserve_proposal_source:
            raise ValueError("Resume source-preservation policy mismatch")


def is_retryable_http_status(status: int) -> bool:
    return status in {502, 503, 504}


def build_cases(rows: list[dict], images: dict) -> dict:
    cases = {}
    for row in rows:
        name = Path(row["image"]).name
        if name in cases:
            raise ValueError("Duplicate Val filename")
        objects = []
        for ann in images[name]["annotations"]:
            x, y, w, h = ann["bbox"]
            objects.append({"id": str(ann["id"]), "classId": ann["category_id"] - 1,
                            "box": [x, y, x + w, y + h]})
        cases[name] = {"image": row["image"], "inputSha256": row["sha256"],
                       "objects": objects, "negativeRegions": [], "exhaustive": True}
    if not cases or set(cases) != set(images):
        raise ValueError("Val catalogue coverage mismatch")
    return cases


def predictions_from_http(rows: list[dict], expected_names: set[str]) -> list[dict]:
    seen, predictions = set(), []
    for row in rows:
        name = row["case"]
        if name in seen or name not in expected_names:
            raise ValueError("Invalid HTTP identity, duplicate, or failed contract")
        seen.add(name)
        if row.get("uploadRejected") is True and row.get("status") in (400, 413):
            continue
        if row.get("serviceFailed") is True and row.get("status", 0) >= 500:
            continue
        if row.get("contractPassed") is not True:
            raise ValueError("Invalid HTTP identity, duplicate, or failed contract")
        for det in row["response"]["detections"]:
            cid, score, box = det["classId"], det["confidence"], det["box"]
            if (type(cid) is not int or cid not in (0, 1) or isinstance(score, bool)
                    or not isinstance(score, (float, int)) or not math.isfinite(score)
                    or not .35 <= score <= 1 or score != det.get("rawConfidence", score)
                    or len(box) != 4 or any(isinstance(v, bool) or not isinstance(v, (int, float))
                                           or not math.isfinite(v) for v in box)
                    or box[2] <= box[0] or box[3] <= box[1]):
                raise ValueError("Invalid visible detector score, class, or geometry")
            x1, y1, x2, y2 = box
            predictions.append({"file_name": name, "category_id": cid + 1,
                                "score": score, "bbox": [x1, y1, x2 - x1, y2 - y1]})
    if seen != expected_names:
        raise ValueError("Incomplete HTTP Val coverage")
    return predictions


def run(dataset: Path, output: Path, device: str, model_key: str, guards: list[str], resume: bool = False,
        preserve_proposal_source: bool = False) -> dict:
    import requests

    if ((output.exists() and not resume) or (resume and not (output / "report.json").is_file())
            or not output.is_relative_to(ROOT) or not dataset.is_relative_to(ROOT)):
        raise ValueError("Use a new in-project output and dataset")
    if not guards or len(guards) != len(set(guards)) or set(guards) - {"on", "off"}:
        raise ValueError("Invalid guard modes")
    registry = ROOT / "backend/models/active.json"
    active = json.loads(registry.read_text(encoding="utf-8"))["models"][model_key]
    checkpoint = ROOT / active["weights"]
    if sha(checkpoint) != active["sha256"]:
        raise ValueError("Active checkpoint identity mismatch")
    manifest = dataset / "manifest.json"
    rows, digest = load_and_validate_manifest(manifest, enforce_counts=False, expected_manifest_sha256=sha(manifest))
    paths = [Path(p).resolve() for p in (dataset / "val_paths.txt").read_text(encoding="utf-8").splitlines() if p.strip()]
    resolved = resolve_val_catalog(rows, dataset, paths)
    images, _ = load_and_validate_val_ground_truth(resolved, dataset)
    cases = build_cases(resolved, images)
    protected = [manifest, dataset / "val_paths.txt", dataset / "test_paths.txt", registry, checkpoint,
                 Path(__file__), ROOT / "weights/clip/ViT-B-32.pt"]
    protected.extend((ROOT / "backend").glob("*.py"))
    # Only hash the configuration files that affect this route. Some archived
    # model subfolders are access-controlled and are not runtime inputs.
    protected.extend([ROOT / "backend/verifier/config.json",
                      ROOT / "backend/verifier/riding-candidate.json"])
    protected.extend(ROOT.glob("runs/supervised_head*/head*.json"))
    for row in resolved:
        protected.extend([Path(row["image"]), Path(row["label"])])
    frozen = {str(p): sha(p) for p in set(protected) if p.is_file()}
    output.mkdir(parents=True, exist_ok=resume)
    catalog = output / "resolved-val-catalog"
    catalog.mkdir(exist_ok=resume)
    if resume:
        if json.loads((catalog / "manifest.json").read_text(encoding="utf-8")) != resolved:
            raise ValueError("Resume catalogue mismatch")
    else:
        write(catalog / "manifest.json", resolved)
    report = {"status": "running", "createdAt": datetime.now(timezone.utc).isoformat(),
              "scope": "Real local HTTP robust pipeline on identical frozen Val. Not independent Test or activation approval. FP background is relative to frozen annotations, not semantic proof.",
              "dataset": str(dataset), "manifestSha256": digest, "validationImages": len(images),
              "confidence": .35, "matchingIoU": .5, "model": model_key,
              "weightsSha256": active["sha256"], "sourceHashes": frozen, "modes": {}, "activeChanged": None}
    if resume:
        prior = json.loads((output / "report.json").read_text(encoding="utf-8"))
        validate_resume_source_policy(prior, preserve_proposal_source)
        for path, expected in prior["sourceHashes"].items():
            if Path(path) != Path(__file__).resolve() and sha(Path(path)) != expected:
                raise ValueError(f"Resume input identity mismatch: {path}")
        if (prior["model"] != model_key or prior["dataset"] != str(dataset)
                or prior["weightsSha256"] != active["sha256"]):
            raise ValueError("Resume configuration mismatch")
        stamp = str(time.time_ns())
        write(output / f"report-before-resume-{stamp}.json", prior)
        report["previousReport"] = f"report-before-resume-{stamp}.json"
        report["resumeNote"] = "Reuse byte-verified HTTP journal with configuration-policy checks. Backend/model/input bytes unchanged; reused responses are not new inference."

    def save():
        write(output / "report.json", report)

    save()
    try:
        for guard in guards:
            env = {k: v for k, v in os.environ.items() if not k.startswith("SHWD_")}
            env.update(SHWD_AMBIGUOUS_HAT_GUARD=guard,
                       SHWD_PRESERVE_PROPOSAL_SOURCE="on" if preserve_proposal_source else "off",
                       SHWD_INFERENCE_DEVICE=device,
                       SHWD_INFERENCE_THREADS="4", PYTHONUTF8="1",
                       YOLO_CONFIG_DIR=str(ROOT / "backend/ultralytics-settings"))
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            api = f"http://127.0.0.1:{port}"
            mode = {"guard": guard, "preserveProposalSource": preserve_proposal_source,
                    "completed": 0, "total": len(cases), "status": "running",
                    "effectiveOverrides": {k: v for k, v in env.items() if k.startswith("SHWD_")}}
            report["modes"][guard] = mode
            save()
            journal_path = output / f"guard-{guard}-responses.jsonl"
            responses = []
            if resume and journal_path.is_file():
                responses = [json.loads(line) for line in journal_path.read_text(encoding="utf-8").splitlines() if line.strip()]
                names = list(cases)[:len(responses)]
                if [r["case"] for r in responses] != names:
                    raise ValueError("Resume journal must be an exact ordered prefix")
                for row in responses:
                    if row["inputSha256"] != cases[row["case"]]["inputSha256"]:
                        raise ValueError("Resume image hash mismatch")
                if responses:
                    predictions_from_http(responses, set(names))
                mode["reusedResponses"] = len(responses)
                mode["completed"] = len(responses)
            with (output / f"guard-{guard}-service.log").open("a" if resume else "w", encoding="utf-8") as log:
                proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", str(port)],
                                        cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                mode.update(servicePid=proc.pid, baseUrl=api)
                started = time.perf_counter()
                try:
                    deadline = time.monotonic() + 60
                    while True:
                        if proc.poll() is not None:
                            raise RuntimeError("Evaluation-owned service exited")
                        try:
                            response = requests.get(api + "/api/health", timeout=2)
                            if response.ok:
                                mode["health"] = response.json()
                                break
                        except requests.RequestException:
                            pass
                        if time.monotonic() > deadline:
                            raise TimeoutError("Evaluation-owned service startup timed out")
                        time.sleep(.5)
                    with journal_path.open("a" if resume else "x", encoding="utf-8") as journal:
                        for name, case in cases.items():
                            if name in {r["case"] for r in responses}:
                                continue
                            image = Path(case["image"])
                            if sha(image) != case["inputSha256"]:
                                raise ValueError("Frozen Val image changed")
                            tick = time.perf_counter()
                            attempts = []
                            for attempt in range(2):
                                response = requests.post(api + "/api/predict", params={"model": model_key, "confidence": .35, "pipeline": "robust"},
                                                         files={"file": (image.name, image.read_bytes(), "image/jpeg")}, timeout=300)
                                attempts.append({"status": response.status_code, "error": response.text[:2000] if not response.ok else None})
                                if not is_retryable_http_status(response.status_code):
                                    break
                            payload = response.json()
                            rejected = response.status_code in (400, 413)
                            failed = response.status_code >= 500
                            if not rejected and not failed:
                                response.raise_for_status()
                            params = payload.get("robustParameters", {})
                            contract = (payload.get("pipeline") == "robust" and params.get("scanScope") == "full_frame"
                                        and params.get("confidence") == .35
                                        and params.get("ambiguousHatGuard", {}).get("enabled") == (guard == "on")
                                        and params.get("preserveProposalSource") == preserve_proposal_source)
                            row = {"case": name, "inputSha256": case["inputSha256"], "status": response.status_code,
                                   "contractPassed": contract, "uploadRejected": rejected,
                                   "serviceFailed": failed, "attempts": attempts,
                                   "wallSeconds": time.perf_counter() - tick, "response": payload}
                            predictions_from_http([row], {name})
                            journal.write(json.dumps(row, allow_nan=False) + "\n")
                            journal.flush()
                            responses.append(row)
                            mode["completed"] = len(responses)
                            if len(responses) % 25 == 0:
                                mode["wallSeconds"] = time.perf_counter() - started
                                save()
                                print(json.dumps({"guard": guard, "completed": len(responses), "total": len(cases), "seconds": round(mode["wallSeconds"], 1)}), flush=True)
                    predictions = predictions_from_http(responses, set(cases))
                    cache = output / f"guard-{guard}-predictions.json"
                    write(cache, predictions)
                    scored = score_cache(catalog, "val", cache, .35, sha(catalog / "manifest.json"))
                    scored["scope"] = "Complete real HTTP Val cache, not raw detector-only. Same frozen annotation and IoU protocol."
                    mode.update(status="completed", scored=scored, wallSeconds=time.perf_counter() - started,
                                uploadRejected=[r["case"] for r in responses if r.get("uploadRejected")],
                                serviceFailed=[r["case"] for r in responses if r.get("serviceFailed")],
                                transientFailures=[r["case"] for r in responses if any(a["status"] >= 500 for a in r.get("attempts", []))],
                                inferenceSucceeded=sum(r["status"] == 200 for r in responses))
                    print(json.dumps({"guard": guard, "perClass": scored["metrics"]["per_class"]}), flush=True)
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        try:
                            proc.wait(timeout=15)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=10)
                    mode["serviceStopped"] = proc.poll() is not None
                    save()
        for path, expected in frozen.items():
            if sha(Path(path)) != expected:
                raise ValueError(f"Protected input changed: {path}")
        report.update(status="completed", activeChanged=False)
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["updatedAt"] = datetime.now(timezone.utc).isoformat()
        save()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--model", choices=("yolov8", "yolo11"), default="yolo11")
    parser.add_argument("--guards", nargs="+", choices=("on", "off"), default=["on", "off"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--preserve-proposal-source", action="store_true")
    args = parser.parse_args()
    run(args.dataset.resolve(), args.output.resolve(), args.device, args.model, args.guards, args.resume,
        args.preserve_proposal_source)
