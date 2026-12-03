"""Evaluate supervised head cascade against preserved incident development regression."""
from __future__ import annotations

import argparse
import atexit
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import load_model, project_binary_detections, weight_path
from backend.head_cascade import (
    add_mirrored_proposals,
    classify_proposals,
    match_detections_to_ground_truth,
    refine_clipped_proposals,
)
from backend.head_proposals import propose_heads
from backend.helmet_verifier import load_verifier
from backend.supervised_head import load_clip_encoder, validate_head_params


def evaluate_validation_cohort(args, encoder, preprocess, params, verifier, context_expansions=None):
    """Diagnostic source-image cohort, never used to tune the crop threshold."""
    dataset = ROOT / "datasets/shwd_9000_v6"
    manifest = dataset / "reports/split_manifest.csv"
    with manifest.open(encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["split"] == "val"]
    random.Random(42).shuffle(rows)
    selected = []
    quotas = {True: (args.limit + 1) // 2, False: args.limit // 2}
    for row in rows:
        labels = (dataset / row["output_label"]).read_text().splitlines()
        has_hat = any(line.split()[0] == "0" for line in labels if line.strip())
        if quotas[has_hat] > 0:
            selected.append(row)
            quotas[has_hat] -= 1
        if not any(quotas.values()):
            break
    result = {"source": "validation diagnostic; not independent test",
              "sourceCsvSha256": file_sha256(manifest), "imageIds": [r["id"] for r in selected],
              "models": {}}
    for key in ("yolov8", "yolo11"):
        model = load_model(key)
        entries = []
        for row in selected:
            with Image.open(dataset / row["output_image"]) as original:
                picture = original.convert("RGB")
            gt = []
            for line in (dataset / row["output_label"]).read_text().splitlines():
                if not line.strip():
                    continue
                cid, x, y, w, h = map(float, line.split())
                gt.append({"classId": int(cid), "box": [(x-w/2)*picture.width,
                          (y-h/2)*picture.height, (x+w/2)*picture.width, (y+h/2)*picture.height]})
            raw = model.predict(picture, conf=args.confidence, imgsz=640, rect=False,
                                iou=.7, max_det=300, device=args.device, verbose=False)[0]
            detections = [{"classId": int(c), "label": "hat" if int(c) == 0 else "person",
                           "box": b, "confidence": float(s)} for b, c, s in
                          zip(raw.boxes.xyxy.tolist(), raw.boxes.cls.tolist(), raw.boxes.conf.tolist())]
            before = project_binary_detections(verifier.verify(picture, detections), picture.width, picture.height)
            props = propose_heads(model, picture, conf=.05, min_score=args.confidence,
                                  imgsz=args.imgsz, device=args.device)["detections"]
            if args.mirror_pass:
                props = add_mirrored_proposals(model, picture, props, device=args.device,
                                               confidence=args.confidence)
            if args.refine_clipped:
                props = refine_clipped_proposals(
                    model, picture, props, device=args.device, imgsz=640, confidence=args.confidence,
                    require_confirmation=args.require_confirmed_tiles
                )
            after = classify_proposals(
                picture, props, encoder, preprocess, params, device=args.device,
                context_expansions=context_expansions
            )
            entries.append({"id": row["id"], "before": match_detections_to_ground_truth(before, gt),
                            "after": match_detections_to_ground_truth(after, gt)})
        totals = {}
        for scope in ("before", "after"):
            counts = {name: sum(e[scope][name] for e in entries) for name in
                      ("gt_count", "detection_count", "matched_correct_labels", "matched_incorrect_labels",
                       "unmatched_count", "false_hardhat_count")}
            covered = counts["matched_correct_labels"] + counts["matched_incorrect_labels"]
            counts["head_recall"] = covered / counts["gt_count"] if counts["gt_count"] else None
            counts["correct_label_head_recall"] = counts["matched_correct_labels"] / counts["gt_count"] if counts["gt_count"] else None
            totals[scope] = counts
        result["models"][key] = {"totals": totals, "images": entries}
    return result


def file_sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    hasher = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_incident_case(case_path: Path) -> list[dict[str, Any]]:
    data = json.loads(case_path.read_text(encoding="utf-8"))
    items = data if isinstance(data, list) else (
        data.get("targets")
        or data.get("annotations")
        or data.get("boxes")
        or data.get("ground_truth")
        or data.get("heads")
        or (data if isinstance(data, list) else [])
    )
    gt_boxes = []
    for it in items:
        b = it.get("box", it.get("bbox", it.get("xyxy")))
        if not b or len(b) != 4:
            continue
        cid = it.get("classId", it.get("class_id"))
        lbl = str(it.get("label", it.get("name", ""))).lower()
        if cid is None:
            cid = 0 if lbl in ("hat", "hardhat", "0") else 1
        gt_boxes.append({
            "box": [float(x) for x in b],
            "classId": int(cid),
            "label": "hat" if int(cid) == 0 else "person",
        })
    return gt_boxes


def annotate_image(image: Image.Image, detections: list[dict[str, Any]], out_path: Path) -> None:
    try:
        from PIL import ImageDraw
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)
        for det in detections:
            box = det.get("box")
            if not box or len(box) != 4:
                continue
            cid = det.get("classId", 1)
            color = (0, 220, 0) if cid == 0 else (255, 140, 0)
            draw.rectangle(box, outline=color, width=3)
            lbl = det.get("label", "hat" if cid == 0 else "person")
            score = det.get("classProbability", det.get("confidence", 0.0))
            draw.text((box[0] + 2, max(0, box[1] - 14)), f"{lbl} {score:.2f}", fill=color)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        annotated.save(out_path)
    except Exception:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate head cascade on incident regression.")
    parser.add_argument("--head", required=True, help="Path to head params JSON")
    parser.add_argument("--output", required=True, help="Path to output directory")
    parser.add_argument("--device", default="cpu", help="Device (cpu or CUDA index)")
    parser.add_argument("--confidence", type=float, default=0.35, help="Detection confidence")
    parser.add_argument("--imgsz", type=int, default=960, help="Resolution for head proposals")
    parser.add_argument("--limit", type=int, default=32, help="Validation diagnostic image count; 0 skips")
    parser.add_argument("--head-detectors", default=None, help="Directory containing nc=1 weights")
    parser.add_argument("--refine-clipped", action="store_true", default=False, help="Opt-in proposal refinement for clipped edge boxes")
    parser.add_argument("--mirror-pass", action="store_true", help="Opt-in horizontal-flip proposal recovery at 640 pixels")
    parser.add_argument("--require-confirmed-tiles", action="store_true", help="Reject internally clipped proposals when ROI re-detection fails; requires --refine-clipped")
    parser.add_argument("--context-expansions", default=None, help="Opt-in comma-separated context expansions for classification, e.g. '0.0,0.12,0.25'")
    args = parser.parse_args()
    if args.require_confirmed_tiles and not args.refine_clipped:
        parser.error('--require-confirmed-tiles requires --refine-clipped')

    import torch
    torch.set_num_threads(4)
    if args.limit < 0 or not 0.05 <= args.confidence <= 0.95:
        parser.error("Invalid limit/confidence")

    context_expansions: list[float] | None = None
    if args.context_expansions is not None:
        parts = [p.strip() for p in args.context_expansions.split(",") if p.strip()]
        if not parts:
            parser.error("--context-expansions must contain at least one float value")
        try:
            context_expansions = [float(p) for p in parts]
        except ValueError as exc:
            parser.error(f"Invalid float in --context-expansions: {exc}")

    args.device = "cuda:" + args.device if args.device.isdecimal() else args.device
    out_dir = Path(args.output).resolve()
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation: {out_dir}")

    is_gpu = args.device.lower().strip() != "cpu" and bool(args.device.strip())
    gpu_lease = None
    if is_gpu:
        from scripts.full_workflow import acquire_gpu_workflow
        gpu_lease = acquire_gpu_workflow()
        atexit.register(gpu_lease.close)

    # Load preserved incident regression files at local runtime only
    case_path = ROOT / "docs" / "model-quality" / "food-caps-20261022" / "case.json"
    img_path = ROOT / "docs" / "model-quality" / "food-caps-20261022" / "regression-original.png"
    if not case_path.is_file() or not img_path.is_file():
        raise FileNotFoundError(f"Incident files missing at {case_path} or {img_path}")

    gt_boxes = load_incident_case(case_path)
    case_data = json.loads(case_path.read_text(encoding="utf-8"))
    if file_sha256(img_path) != case_data["sha256"] or not gt_boxes:
        raise ValueError("Incident integrity/annotations invalid")
    picture = Image.open(img_path).convert("RGB")

    # Load head parameters and encoder
    head_file = Path(args.head).resolve()
    head_params = validate_head_params(json.loads(head_file.read_text(encoding="utf-8")))
    head_file_sha = file_sha256(head_file)
    clip_encoder, clip_preprocess, clip_sha, _ = load_clip_encoder(ROOT, device=args.device)
    if clip_sha.lower() != head_params["encoder_sha256"].lower():
        raise ValueError(
            f"CLIP encoder SHA256 mismatch: loaded {clip_sha} but head_params expects {head_params['encoder_sha256']}"
        )
    out_dir.mkdir(parents=True, exist_ok=False)

    models_to_test = ["yolov8", "yolo11"]
    checkpoint_shas: dict[str, str] = {}
    for key in models_to_test:
        wp = weight_path(key)
        if wp.is_file():
            checkpoint_shas[key] = file_sha256(wp)

    verifier = load_verifier(ROOT)
    if verifier is None or not callable(getattr(verifier, "verify", None)):
        raise ValueError("A real callable verifier.verify is required for baseline evaluation")

    # Establish BEFORE baseline: raw single-pass 640 + CLIP verifier + binary projection
    before_results: dict[str, Any] = {}
    for key in models_to_test:
        model = load_model(key)
        t0 = time.perf_counter()
        pred = model.predict(
            picture, conf=args.confidence, imgsz=640, rect=False, iou=0.7, max_det=300,
            device=args.device, verbose=False
        )[0]
        raw_dets = []
        for b, c, s in zip(pred.boxes.xyxy.cpu().tolist(), pred.boxes.cls.cpu().tolist(), pred.boxes.conf.cpu().tolist()):
            cid = int(c)
            raw_dets.append({
                "classId": cid, "rawClassId": cid, "label": "hat" if cid == 0 else "person",
                "confidence": float(s), "box": [float(x) for x in b]
            })
        v_dets = verifier.verify(picture, raw_dets)
        projected = project_binary_detections(v_dets, picture.width, picture.height)
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        matching = match_detections_to_ground_truth(projected, gt_boxes, iou_threshold=0.5)
        before_results[key] = {
            "wall_latency_ms": lat_ms, "detections_count": len(projected),
            "matching": matching, "detections": projected
        }
        annotate_image(picture, projected, out_dir / f"annotated_before_{key}.png")

    # Evaluate AFTER head cascade pipeline: propose_heads -> classify_proposals -> unique matching
    after_results: dict[str, Any] = {}
    for key in models_to_test:
        model = load_model(key)
        t0 = time.perf_counter()
        prop_out = propose_heads(
            model, picture, imgsz=args.imgsz, conf=0.05, min_score=args.confidence, device=args.device
        )
        proposals = prop_out["detections"]
        if args.mirror_pass:
            proposals = add_mirrored_proposals(model, picture, proposals, device=args.device,
                                               confidence=args.confidence)
        if args.refine_clipped:
            proposals = refine_clipped_proposals(
                model, picture, proposals, device=args.device, imgsz=640, confidence=args.confidence,
                require_confirmation=args.require_confirmed_tiles
            )
        classified = classify_proposals(
            picture, proposals, clip_encoder, clip_preprocess, head_params, device=args.device,
            context_expansions=context_expansions
        )
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        matching = match_detections_to_ground_truth(classified, gt_boxes, iou_threshold=0.5)
        after_results[key] = {
            "wall_latency_ms": lat_ms, "proposals_count": len(proposals),
            "detections_count": len(classified), "matching": matching, "detections": classified
        }
        annotate_image(picture, classified, out_dir / f"annotated_after_{key}.png")

    # Evaluate optional standalone nc=1 head detector checkpoints
    head_detectors_results: dict[str, Any] = {}
    if args.head_detectors:
        hd_dir = Path(args.head_detectors).resolve()
        if not hd_dir.is_dir():
            raise FileNotFoundError(f"Head detectors directory not found: {hd_dir}")
        from ultralytics import YOLO
        for key in models_to_test:
            cand = hd_dir / key / "weights" / "best.pt"
            if not cand.is_file():
                cand = hd_dir / f"{key}.pt"
            if not cand.is_file():
                raise FileNotFoundError(f"Missing head detector checkpoint for '{key}' in {hd_dir}")
            sha_before = file_sha256(cand)
            if not sha_before:
                raise RuntimeError(f"Failed to hash checkpoint before load: {cand}")
            nc1_m = YOLO(str(cand), task="detect")
            if len(nc1_m.names) != 1:
                raise ValueError("Expected one-class head-localization checkpoint")
            t0 = time.perf_counter()
            hd_props = propose_heads(
                nc1_m, picture, imgsz=args.imgsz, conf=0.05, min_score=args.confidence, device=args.device
            )["detections"]
            if args.mirror_pass:
                hd_props = add_mirrored_proposals(nc1_m, picture, hd_props, device=args.device,
                                                 confidence=args.confidence)
            if args.refine_clipped:
                hd_props = refine_clipped_proposals(
                    nc1_m, picture, hd_props, device=args.device, imgsz=640, confidence=args.confidence,
                    require_confirmation=args.require_confirmed_tiles
                )
            hd_classified = classify_proposals(
                picture, hd_props, clip_encoder, clip_preprocess, head_params, device=args.device,
                context_expansions=context_expansions
            )
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            sha_after = file_sha256(cand)
            if sha_after != sha_before:
                raise RuntimeError(f"Checkpoint altered during evaluation: {cand}")
            hd_match = match_detections_to_ground_truth(hd_classified, gt_boxes, iou_threshold=0.5)
            head_detectors_results[key] = {
                "checkpoint": str(cand), "checkpoint_sha256": sha_before,
                "wall_latency_ms": lat_ms, "proposals_count": len(hd_props),
                "detections_count": len(hd_classified), "matching": hd_match,
                "detections": hd_classified,
            }
            annotate_image(picture, hd_classified, out_dir / f"annotated_hd_{key}.png")

    summary = {
        "version": 1,
        "evaluation_type": "development_regression",
        "servingChanged": False,
        "independentTest": False,
        "incident": {
            "case_file": str(case_path),
            "image_file": str(img_path),
            "expected_heads_count": len(gt_boxes),
        },
        "head_params_sha256": head_file_sha,
        "clip_encoder_sha256": clip_sha,
        "checkpoint_shas": checkpoint_shas,
        "parameters": {
            "confidence": args.confidence,
            "imgsz": args.imgsz,
            "device": args.device,
            "limit": args.limit,
            "refine_clipped": bool(args.refine_clipped),
            "mirror_pass": bool(args.mirror_pass),
            "require_confirmed_tiles": bool(args.require_confirmed_tiles),
            "context_expansions": context_expansions,
        },
        "before_baseline": before_results,
        "after_head_cascade": after_results,
        "head_detectors_nc1": head_detectors_results if head_detectors_results else None,
        "validation_diagnostic": evaluate_validation_cohort(
            args, clip_encoder, clip_preprocess, head_params, verifier, context_expansions=context_expansions
        ) if args.limit else None,
        "note": "Case evidence only, development regression evaluation; does not imply full test or physical camera FPS. Model serving unchanged."
    }

    summary_file = out_dir / "summary.json"
    summary_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Evaluation complete. Summary written to {summary_file}")
    if gpu_lease is not None:
        gpu_lease.close()


if __name__ == "__main__":
    main()
