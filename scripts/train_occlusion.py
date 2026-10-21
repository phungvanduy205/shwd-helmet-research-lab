"""Standalone occlusion & false-positive experiment CLI for SHWD models."""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in [str(ROOT), str(ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["PYTHONUTF8"] = "1"
os.environ["YOLO_CONFIG_DIR"] = str((ROOT / "backend" / "ultralytics-settings").resolve())

import torch
import yaml
from full_workflow import acquire_gpu_workflow, atomic_json
from ultralytics import YOLO


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def count_train_images(yaml_path: Path) -> int:
    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    train_entry = Path(cfg.get("train", ""))
    root_dir = Path(cfg.get("path", yaml_path.parent))
    target = train_entry if train_entry.is_absolute() else (root_dir / train_entry).resolve()
    if target.is_file() and target.suffix == ".txt":
        with open(target, "r", encoding="utf-8") as f:
            return len([ln for ln in f if ln.strip()])
    if target.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        return len([x for x in target.rglob("*") if x.suffix.lower() in exts])
    return 0


def count_test_images_and_labels(yaml_path: Path):
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        test_entry = cfg.get("test") or cfg.get("val", "")
        if not test_entry:
            return None, None
        test_path = Path(test_entry)
        root_dir = Path(cfg.get("path", yaml_path.parent))
        target = test_path if test_path.is_absolute() else (root_dir / test_path).resolve()

        img_files = []
        if target.is_file() and target.suffix == ".txt":
            with open(target, "r", encoding="utf-8") as f:
                img_files = [Path(ln.strip()) for ln in f if ln.strip()]
        elif target.is_dir():
            exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            img_files = [x for x in target.rglob("*") if x.suffix.lower() in exts]

        test_img_count = len(img_files) if img_files else None
        if not img_files:
            return None, None

        targets_per_cls = {}
        found_any_labels = False
        for img_p in img_files:
            str_p = str(img_p)
            lbl_p = None
            if "/images/" in str_p or "\\images\\" in str_p:
                lbl_str = str_p.replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")
                cand = Path(lbl_str).with_suffix(".txt")
                if cand.is_file():
                    lbl_p = cand
            if lbl_p is None:
                cand = img_p.with_suffix(".txt")
                if cand.is_file():
                    lbl_p = cand
            if lbl_p and lbl_p.is_file():
                found_any_labels = True
                with open(lbl_p, "r", encoding="utf-8") as lf:
                    for line in lf:
                        parts = line.strip().split()
                        if parts:
                            try:
                                c = int(parts[0])
                                targets_per_cls[c] = targets_per_cls.get(c, 0) + 1
                            except ValueError:
                                pass
        return test_img_count, (targets_per_cls if found_any_labels else None)
    except Exception:
        return None, None


def _clean_float(val):
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except (ValueError, TypeError):
        return None


def _safe_scalar_float(val, default=0.0):
    if val is None:
        return default
    try:
        if hasattr(val, "item"):
            val = val.item()
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return default
        return f
    except Exception:
        return default


def parse_metrics(results):
    b = getattr(results, "box", None)
    if b is None:
        b = results
    names = getattr(results, "names", getattr(b, "names", {}))
    if not isinstance(names, dict):
        names = {}

    raw_p = getattr(b, "p", None)
    p_l = [float(x) for x in raw_p] if raw_p is not None else None

    raw_r = getattr(b, "r", None)
    r_l = [float(x) for x in raw_r] if raw_r is not None else None

    raw_ap50 = getattr(b, "ap50", None)
    a50_l = [float(x) for x in raw_ap50] if raw_ap50 is not None else None

    raw_maps = getattr(b, "maps", None)
    maps_l = [float(x) for x in raw_maps] if raw_maps is not None else None

    raw_ap = getattr(b, "ap", None)

    raw_ap_cls = getattr(b, "ap_class_index", None)
    if raw_ap_cls is not None:
        if hasattr(raw_ap_cls, "tolist"):
            raw_ap_cls = raw_ap_cls.tolist()
        ap_cls_list = [int(x) for x in raw_ap_cls]
    else:
        ap_cls_list = None

    if not names and ap_cls_list is not None:
        names = {i: str(i) for i in ap_cls_list}

    per_cls = {}
    for idx_raw, name in names.items():
        try:
            cls_id = int(idx_raw)
        except (ValueError, TypeError):
            cls_id = idx_raw

        if ap_cls_list is not None:
            if cls_id not in ap_cls_list:
                per_cls[str(name)] = {
                    "precision": None,
                    "recall": None,
                    "mAP50": None,
                    "mAP50_95": None,
                }
                continue
            k = ap_cls_list.index(cls_id)
        else:
            k = cls_id if isinstance(cls_id, int) else None

        prec = _clean_float(p_l[k]) if (p_l is not None and k is not None and k < len(p_l)) else None
        rec = _clean_float(r_l[k]) if (r_l is not None and k is not None and k < len(r_l)) else None
        a50 = _clean_float(a50_l[k]) if (a50_l is not None and k is not None and k < len(a50_l)) else None

        a50_95 = None
        if maps_l is not None:
            if isinstance(cls_id, int) and cls_id < len(maps_l) and len(maps_l) >= len(names):
                a50_95 = _clean_float(maps_l[cls_id])
            elif k is not None and k < len(maps_l):
                a50_95 = _clean_float(maps_l[k])

        if a50_95 is None and raw_ap is not None and k is not None:
            try:
                if k < len(raw_ap):
                    ap_row = raw_ap[k]
                    if hasattr(ap_row, "mean"):
                        a50_95 = _clean_float(ap_row.mean())
                    elif hasattr(ap_row, "__iter__"):
                        row_vals = [float(x) for x in ap_row]
                        a50_95 = _clean_float(sum(row_vals) / len(row_vals)) if row_vals else None
                    else:
                        a50_95 = _clean_float(ap_row)
            except Exception:
                a50_95 = None

        per_cls[str(name)] = {
            "precision": prec,
            "recall": rec,
            "mAP50": a50,
            "mAP50_95": a50_95,
        }

    return {
        "aggregate": {
            "precision": _safe_scalar_float(getattr(b, "mp", None), 0.0),
            "recall": _safe_scalar_float(getattr(b, "mr", None), 0.0),
            "mAP50": _safe_scalar_float(getattr(b, "map50", None), 0.0),
            "mAP50_95": _safe_scalar_float(getattr(b, "map", None), 0.0),
        },
        "per_class": per_cls,
    }


def verify_model_names(model_or_names):
    if hasattr(model_or_names, "names"):
        names = model_or_names.names
    elif isinstance(model_or_names, dict):
        names = model_or_names
    else:
        raise ValueError(f"Cannot verify model names from object of type {type(model_or_names)}")
    if not isinstance(names, dict):
        raise ValueError(f"Model names must be a dict, got {type(names)}")
    norm = {int(k): str(v).strip().lower() for k, v in names.items()}
    if norm != {0: "hat", 1: "person"}:
        raise ValueError(
            f"Model names verification failed: expected exactly {{0: 'hat', 1: 'person'}}, got {names}"
        )


def eval_challenge(model, cases, device):
    verify_model_names(model)
    hat_ids = {0}
    raw, summary = [], {}
    for c in cases:
        exp_hat = c.get("expected_hat_count", 0)
        if exp_hat != 0:
            raise ValueError(
                f"Challenge case {c.get('id')} has expected_hat_count={exp_hat}, must be 0"
            )
        img_raw = Path(c["image"])
        img_p = img_raw if img_raw.is_absolute() else (ROOT / img_raw).resolve()
        if not img_p.is_file():
            raise FileNotFoundError(f"Challenge case image not found: {img_p}")
        preds = model.predict(
            source=str(img_p),
            conf=0.35,
            imgsz=640,
            iou=0.7,
            max_det=300,
            device=device,
            verbose=False,
        )
        boxes_out = []
        if preds and len(preds) > 0 and preds[0].boxes is not None:
            for cls_t, conf_t, xy in zip(preds[0].boxes.cls, preds[0].boxes.conf, preds[0].boxes.xyxy):
                if int(cls_t.item()) in hat_ids and float(conf_t.item()) >= 0.35:
                    boxes_out.append({
                        "conf": round(float(conf_t.item()), 4),
                        "box": [round(float(v), 2) for v in xy.tolist()],
                    })
        k = (str(c.get("kind", "unknown")), str(c.get("group", "unknown")))
        if k not in summary:
            summary[k] = {"cases": 0, "fp_cases": 0, "fp_count": 0}
        summary[k]["cases"] += 1
        summary[k]["fp_count"] += len(boxes_out)
        if len(boxes_out) > 0:
            summary[k]["fp_cases"] += 1
        raw.append({
            "id": c.get("id"),
            "image": str(img_p),
            "kind": k[0],
            "group": k[1],
            "expected_hat_count": exp_hat,
            "fp_count": len(boxes_out),
            "fp_boxes": boxes_out,
        })
    return raw, summary


def main():
    parser = argparse.ArgumentParser(description="Occlusion experiment CLI")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to data.yaml")
    parser.add_argument("--challenge", type=Path, required=True, help="Path to challenge cases JSON")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", default="0")
    parser.add_argument("--prefix", type=str, default="occlusion_20261020")
    args = parser.parse_args()

    if args.epochs <= 0:
        raise ValueError(f"--epochs must be positive, got {args.epochs}")
    if args.batch <= 0:
        raise ValueError(f"--batch must be positive, got {args.batch}")
    if args.workers < 0:
        raise ValueError(f"--workers cannot be negative, got {args.workers}")

    prefix = args.prefix.strip() if args.prefix else ""
    if not prefix or "/" in prefix or "\\" in prefix or ".." in prefix:
        raise ValueError(f"Invalid prefix '{args.prefix}': must be a safe single folder name")

    dataset_p = args.dataset if args.dataset.is_absolute() else (ROOT / args.dataset).resolve()
    if not dataset_p.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset_p}")

    challenge_p = args.challenge if args.challenge.is_absolute() else (ROOT / args.challenge).resolve()
    if not challenge_p.is_file():
        raise FileNotFoundError(f"Challenge JSON not found: {challenge_p}")

    with open(challenge_p, "r", encoding="utf-8") as f:
        challenge_cases = json.load(f)
    if not isinstance(challenge_cases, list) or len(challenge_cases) == 0:
        raise ValueError(f"Challenge cases file must contain a non-empty list, got {type(challenge_cases)}")
    for c in challenge_cases:
        if c.get("expected_hat_count", 0) != 0:
            raise ValueError(f"Challenge case {c.get('id')} has expected_hat_count != 0: {c.get('expected_hat_count')}")
        c_img = Path(c["image"])
        c_img_p = c_img if c_img.is_absolute() else (ROOT / c_img).resolve()
        if not c_img_p.is_file():
            raise FileNotFoundError(f"Challenge case image not found: {c_img_p}")

    models_cfg = {
        "yolov8n": (ROOT / "runs" / "yolov8n_shwd_full_20261019" / "weights" / "best.pt").resolve(),
        "yolo11n": (ROOT / "runs" / "yolo11n_shwd_full_20261019" / "weights" / "best.pt").resolve(),
    }
    for m_key, init_pt in models_cfg.items():
        if not init_pt.is_file():
            raise FileNotFoundError(f"Initial weights for {m_key} not found: {init_pt}")

    status_dir = (ROOT / "docs" / "model-quality" / prefix).resolve()
    if status_dir.exists():
        raise FileExistsError(f"Status parent folder docs/model-quality/{prefix} already exists")

    for m_key in models_cfg:
        run_d = (ROOT / "runs" / f"{m_key}_{prefix}").resolve()
        if run_d.exists():
            raise FileExistsError(f"Run output directory {run_d} already exists")

    # Acquire GPU workflow directly once before creating statusdir
    _lock_handle = acquire_gpu_workflow()

    status_dir.mkdir(parents=True, exist_ok=False)
    status_file = status_dir / "status.json"
    eval_dir = status_dir / "eval_reports"
    eval_dir.mkdir(parents=True, exist_ok=True)

    dataset_sha = sha256_file(dataset_p)
    train_count = count_train_images(dataset_p)

    results_data = {
        "dataset": {"path": str(dataset_p), "sha256": dataset_sha, "train_count": train_count},
        "models": {},
        "caveats": [
            "YOLO11 baseline trained only 70 epochs historically; incomplete baseline, compare to initial checkpoint.",
            "Synthetic challenge cases are reported separately from real photos; do not treat synthetic as real data.",
            "Challenge test set is constructed/real and small; does not assert all occlusion/false positive cases fixed.",
            "No live threshold or served checkpoint was altered; zero helmet registration kept untouched.",
        ],
    }
    csv_rows = []

    def save_incremental():
        csv_file = status_dir / "challenge_summary.csv"
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["model", "phase", "kind", "group", "total_cases", "fp_cases", "fp_count"])
            writer.writerows(csv_rows)
        atomic_json(status_dir / "result.json", results_data)

    try:
        for m_key, init_pt in models_cfg.items():
            run_name = f"{m_key}_{prefix}"
            h_before = sha256_file(init_pt)
            try:
                ckpt = torch.load(init_pt, map_location="cpu", weights_only=False)
                if isinstance(ckpt, dict):
                    src_epoch = ckpt.get("epoch", -1)
                    src_epoch = -1 if src_epoch is None else int(src_epoch)
                else:
                    src_epoch = -1
            except Exception:
                src_epoch = -1

            atomic_json(status_file, {"model": m_key, "name": run_name, "phase": "baseline_val", "epoch": 0, "total": args.epochs})
            base_model = YOLO(str(init_pt))
            verify_model_names(base_model)
            base_val = parse_metrics(base_model.val(
                data=str(dataset_p),
                split="val",
                device=args.device,
                batch=args.batch,
                workers=args.workers,
                plots=False,
                project=str(eval_dir),
                name=f"baselineval-{m_key}",
                exist_ok=False,
            ))
            ch_raw_pre, ch_sum_pre = eval_challenge(base_model, challenge_cases, args.device)
            for (kind, grp), s in ch_sum_pre.items():
                csv_rows.append([m_key, "before", kind, grp, s["cases"], s["fp_cases"], s["fp_count"]])

            train_model = YOLO(str(init_pt))
            verify_model_names(train_model)

            def on_train_epoch_end(trainer):
                ep = int(getattr(trainer, "epoch", 0)) + 1
                atomic_json(status_file, {"model": m_key, "name": run_name, "epoch": ep, "total": args.epochs, "phase": "training"})
            train_model.add_callback("on_train_epoch_end", on_train_epoch_end)

            train_settings = dict(
                data=str(dataset_p),
                epochs=args.epochs,
                batch=args.batch,
                imgsz=640,
                device=args.device,
                workers=args.workers,
                optimizer="AdamW",
                lr0=0.0003,
                lrf=0.1,
                seed=42,
                deterministic=True,
                patience=args.epochs,
                warmup_epochs=1,
                project=str((ROOT / "runs").resolve()),
                name=run_name,
                exist_ok=False,
                cache=False,
                plots=True,
                mosaic=0.3,
                close_mosaic=3,
            )
            train_model.train(**train_settings)

            h_after = sha256_file(init_pt)
            if h_before != h_after:
                raise RuntimeError(f"Source checkpoint mutated! {init_pt}")

            actual_completed_epochs = int(getattr(getattr(train_model, "trainer", None), "epoch", args.epochs - 1)) + 1

            best_pt = (ROOT / "runs" / run_name / "weights" / "best.pt").resolve()
            if not best_pt.is_file():
                raise FileNotFoundError(f"Trained best weights not found: {best_pt}")
            best_hash = sha256_file(best_pt)

            best_model = YOLO(str(best_pt))
            verify_model_names(best_model)

            atomic_json(status_file, {"model": m_key, "name": run_name, "phase": "finetuned_val", "epoch": args.epochs, "total": args.epochs})
            fine_val = parse_metrics(best_model.val(
                data=str(dataset_p),
                split="val",
                device=args.device,
                batch=args.batch,
                workers=args.workers,
                plots=False,
                project=str(eval_dir),
                name=f"finetunedval-{m_key}",
                exist_ok=False,
            ))

            atomic_json(status_file, {"model": m_key, "name": run_name, "phase": "final_test", "epoch": args.epochs, "total": args.epochs})
            test_out = best_model.val(
                data=str(dataset_p),
                split="test",
                device=args.device,
                batch=args.batch,
                workers=args.workers,
                plots=False,
                project=str(eval_dir),
                name=f"finaltest-{m_key}",
                exist_ok=False,
            )
            test_scores = parse_metrics(test_out)

            raw_nt = getattr(test_out, "nt_per_class", None)
            if raw_nt is None and hasattr(test_out, "box"):
                raw_nt = getattr(test_out.box, "nt_per_class", None)
            if raw_nt is None and hasattr(test_out, "validator"):
                raw_nt = getattr(test_out.validator, "nt_per_class", None)

            if raw_nt is not None:
                if hasattr(raw_nt, "tolist"):
                    raw_nt = raw_nt.tolist()
                targets_per_class = [int(x) for x in raw_nt]
            else:
                targets_per_class = None

            test_img_count, test_lbl_counts = count_test_images_and_labels(dataset_p)
            if targets_per_class is None and test_lbl_counts is not None:
                targets_per_class = [test_lbl_counts.get(cls_idx, 0) for cls_idx in sorted(best_model.names.keys())]

            test_scores["counts"] = {
                "targets_per_class": targets_per_class,
                "test_image_count": test_img_count,
            }

            atomic_json(status_file, {"model": m_key, "name": run_name, "phase": "challenge_post", "epoch": args.epochs, "total": args.epochs})
            ch_raw_post, ch_sum_post = eval_challenge(best_model, challenge_cases, args.device)
            for (kind, grp), s in ch_sum_post.items():
                csv_rows.append([m_key, "after", kind, grp, s["cases"], s["fp_cases"], s["fp_count"]])

            results_data["models"][m_key] = {
                "provenance": {
                    "initial_weights": str(init_pt),
                    "initial_sha256": h_before,
                    "verified_unchanged": (h_before == h_after),
                    "source_epoch": src_epoch,
                    "best_weights": str(best_pt),
                    "best_sha256": best_hash,
                    "best_weight_hash": best_hash,
                    "dataset_sha256": dataset_sha,
                    "completed_epochs": actual_completed_epochs,
                    "settings": train_settings,
                    "incomplete_baseline": (m_key == "yolo11n"),
                },
                "baseline_val": base_val,
                "finetuned_val": fine_val,
                "final_test": test_scores,
                "challenge": {
                    "before": {"summary": {f"{k[0]}|{k[1]}": v for k, v in ch_sum_pre.items()}, "raw": ch_raw_pre},
                    "after": {"summary": {f"{k[0]}|{k[1]}": v for k, v in ch_sum_post.items()}, "raw": ch_raw_post},
                },
            }

            save_incremental()

        atomic_json(status_file, {"phase": "completed", "prefix": prefix, "result_file": str(status_dir / "result.json")})
    except Exception as e:
        atomic_json(status_file, {"phase": "failed", "error": str(e), "exception": repr(e), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()

