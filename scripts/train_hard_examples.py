"""Standalone hard-example sampling and paired YOLO finetune CLI."""
import argparse
import hashlib
import json
import math
import os
import sys
import traceback
from copy import deepcopy
from pathlib import Path
from PIL import Image, ImageDraw
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in [str(ROOT), str(ROOT / "scripts")]:
    if p not in sys.path:
        sys.path.insert(0, p)

from full_workflow import acquire_gpu_workflow, atomic_json

SOURCE_WEIGHTS = {
    "yolov8": ROOT / "runs" / "yolov8n_occlusion_20261021_cpu" / "weights" / "best.pt",
    "yolo11": ROOT / "runs" / "yolo11n_occlusion_20261021_cpu" / "weights" / "best.pt",
}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _clean_float(val):
    if val is None:
        return None
    try:
        f = float(val.item() if hasattr(val, "item") else val)
        return f if math.isfinite(f) else None
    except Exception:
        return None


def verify_model_names(model):
    names = getattr(model, "names", {})
    if not isinstance(names, dict) or {int(k): str(v).strip().lower() for k, v in names.items()} != {0: "hat", 1: "person"}:
        raise ValueError(f"Expected exact {{0: 'hat', 1: 'person'}}, got {names}")


def box_iou(b1, b2):
    ix1, iy1, ix2, iy2 = max(b1[0], b2[0]), max(b1[1], b2[1]), min(b1[2], b2[2]), min(b1[3], b2[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    area2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0.0 else 0.0


def score_detections(preds: list, gts: list) -> tuple:
    parsed_p = [{"box": p.get("box", p.get("bbox", [])), "class_id": int(p.get("class_id", p.get("cls", 0)))} for p in preds]
    parsed_g = [{"box": g.get("box", g.get("bbox", [])), "class_id": int(g.get("class_id", g.get("cls", 0)))} for g in gts]
    cands = [(box_iou(p["box"], g["box"]), pi, gi) for pi, p in enumerate(parsed_p) for gi, g in enumerate(parsed_g) if p["class_id"] == g["class_id"]]
    cands = sorted([c for c in cands if c[0] >= 0.5], key=lambda x: x[0], reverse=True)
    mp, mg = set(), set()
    for _, pi, gi in cands:
        if pi not in mp and gi not in mg:
            mp.add(pi); mg.add(gi)
    unmatched = sum(1 for i, p in enumerate(parsed_p) if p["class_id"] == 0 and i not in mp)
    missing = sum(1 for j, g in enumerate(parsed_g) if g["class_id"] == 0 and j not in mg)
    conflicts = sum(1 for i, p in enumerate(parsed_p) if i not in mp and p["class_id"] == 0
                    and any(box_iou(p["box"], g["box"]) >= 0.3 for g in parsed_g if g["class_id"] == 1))
    score = 2 * conflicts + unmatched + missing
    return score, {"score": score, "conflicts": conflicts, "conflict_count": conflicts,
                  "unmatched_hat": unmatched, "unmatched_hat_count": unmatched,
                  "missing_hat": missing, "missing_hat_count": missing}


def validate_inventory(inv: dict):
    cfg_p = Path(inv["config_path"])
    if not cfg_p.is_file() or sha256_file(cfg_p) != inv["config_hash"]:
        raise ValueError(f"Dataset config hash mismatch for {cfg_p}")
    for k, h in inv["weights_hashes"].items():
        wp = SOURCE_WEIGHTS.get(k)
        if not wp or not wp.is_file() or sha256_file(wp) != h:
            raise ValueError(f"Source weight hash mismatch for {k}: {wp}")
    for it in inv["images"]:
        ip, lp = Path(it["image_path"]), Path(it["label_path"])
        if not ip.is_file() or sha256_file(ip) != it["image_sha256"]:
            raise ValueError(f"Image hash mismatch for {ip}")
        if not lp.is_file() or sha256_file(lp) != it["label_sha256"]:
            raise ValueError(f"Label hash mismatch for {lp}")


def make_contact_sheet(out_dir: Path, selected_hard: list, train_scores: dict):
    target = selected_hard[:24]
    tw, th, cols = 320, 320, min(6, len(target)) if target else 1
    rows = (len(target) + cols - 1) // cols if target else 1
    sheet = Image.new("RGB", (cols * tw, rows * th), (30, 30, 30))
    for idx, ip in enumerate(target):
        try:
            im = Image.open(ip).convert("RGB")
            draw, d = ImageDraw.Draw(im), train_scores.get(ip, {})
            for g in d.get("gts", []):
                col = (255, 255, 0) if g["class_id"] == 0 else (0, 150, 255)
                draw.rectangle(g["box"], outline=col, width=2)
                draw.text((g["box"][0] + 2, g["box"][1] + 2), f"GT{g['class_id']}", fill=col)
            for p in d.get("v8_preds", []):
                if p["class_id"] == 0:
                    draw.rectangle(p["box"], outline=(0, 255, 0), width=2)
            for p in d.get("y11_preds", []):
                if p["class_id"] == 0:
                    draw.rectangle(p["box"], outline=(255, 0, 255), width=2)
            sheet.paste(im.resize((tw, th)), ((idx % cols) * tw, (idx // cols) * th))
        except Exception:
            pass
    sheet.save(out_dir / "contact-sheet.jpg", "JPEG", quality=85)


def phase_prepare(args, out_dir: Path, dataset_p: Path, status_file: Path):
    if (out_dir / "inventory.json").exists():
        raise FileExistsError(f"inventory.json exists in {out_dir}. Refusing overwrite.")
    if not dataset_p.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {dataset_p}")
    with open(dataset_p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    raw_names = cfg.get("names")
    names_map = {i: str(v).strip().lower() for i, v in enumerate(raw_names)} if isinstance(raw_names, list) else (
        {int(k): str(v).strip().lower() for k, v in raw_names.items()} if isinstance(raw_names, dict) else {})
    if names_map != {0: "hat", 1: "person"}:
        raise ValueError(f"Dataset names must be exact {{0: 'hat', 1: 'person'}}, got {names_map}")

    base = Path(cfg.get("path", dataset_p.parent))
    base = base if base.is_absolute() else (dataset_p.parent / base).resolve()
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    split_items, split_shas, split_dirs = {}, {}, {}
    for sp in ["train", "val", "test"]:
        if sp not in cfg or not cfg[sp]:
            raise ValueError(f"Missing required split '{sp}' in dataset YAML")
        tgt = Path(cfg[sp])
        tgt = tgt if tgt.is_absolute() else (base / tgt).resolve()
        if not tgt.is_dir():
            raise FileNotFoundError(f"Split directory for '{sp}' not found: {tgt}")
        split_dirs[sp] = tgt
        img_files = sorted([p for p in tgt.rglob("*") if p.suffix.lower() in exts and p.is_file()])
        if not img_files:
            raise ValueError(f"Split '{sp}' contains no images: {tgt}")

        items = []
        for img_p in img_files:
            s_p = str(img_p)
            cand1 = Path(s_p.replace("/images/", "/labels/").replace("\\images\\", "\\labels\\")).with_suffix(".txt")
            cand2 = img_p.with_suffix(".txt")
            lbl_p = cand1 if cand1.is_file() else (cand2 if cand2.is_file() else None)
            if lbl_p is None:
                raise FileNotFoundError(f"Missing corresponding label for image {img_p}")

            rows = []
            with open(lbl_p, "r", encoding="utf-8") as lf:
                for line in lf:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    if len(parts) != 5 or parts[0] not in ("0", "1"):
                        raise ValueError(f"Malformed YOLO row in {lbl_p}: {line}")
                    try:
                        cid, xc, yc, w, h = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    except ValueError:
                        raise ValueError(f"Non-numeric coordinates in {lbl_p}: {line}")
                    if not all(math.isfinite(v) for v in (xc, yc, w, h)) or w <= 0.0 or h <= 0.0:
                        raise ValueError(f"Invalid non-finite or non-positive box in {lbl_p}: {line}")
                    x1, y1, x2, y2, tol = xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0, 1e-6
                    if x1 < -tol or y1 < -tol or x2 > 1.0 + tol or y2 > 1.0 + tol:
                        raise ValueError(f"Box edges out of [0, 1] (tol 1e-6) in {lbl_p}: {line}")
                    rows.append([cid, xc, yc, w, h])

            try:
                with Image.open(img_p) as im:
                    im_w, im_h = im.size
                    im.verify()
            except Exception as e:
                raise ValueError(f"Image {img_p} unreadable or corrupt: {e}")

            img_sha, lbl_sha = sha256_file(img_p), sha256_file(lbl_p)
            if img_sha in split_shas.get(sp, {}):
                raise ValueError(f"Duplicate image in '{sp}' split: {img_p}")
            for other_sp, other_dict in split_shas.items():
                if other_sp != sp and img_sha in other_dict:
                    raise ValueError(f"Cross-split leakage: {img_p} in '{sp}' also in '{other_sp}'")
            split_shas.setdefault(sp, {})[img_sha] = img_p

            def _rel(p):
                try:
                    return p.resolve().relative_to(ROOT).as_posix()
                except ValueError:
                    return p.resolve().as_posix()

            items.append({
                "split": sp, "image_path": str(img_p.resolve()), "image_rel": _rel(img_p),
                "label_path": str(lbl_p.resolve()), "label_rel": _rel(lbl_p),
                "image_sha256": img_sha, "label_sha256": lbl_sha, "width": im_w, "height": im_h, "rows": rows,
            })
        split_items[sp] = items

    weights_hashes = {}
    for k, wp in SOURCE_WEIGHTS.items():
        if not wp.is_file():
            raise FileNotFoundError(f"Source weight for {k} not found: {wp}")
        weights_hashes[k] = sha256_file(wp)

    inv = {
        "config_path": str(dataset_p.resolve()), "config_hash": sha256_file(dataset_p),
        "train_dir": str(split_dirs["train"].resolve()), "val_dir": str(split_dirs["val"].resolve()),
        "test_dir": str(split_dirs["test"].resolve()), "weights_hashes": weights_hashes,
        "weights_paths": {k: str(v.resolve()) for k, v in SOURCE_WEIGHTS.items()},
        "splits": {k: len(v) for k, v in split_items.items()},
        "images": [it for sp in ["train", "val", "test"] for it in split_items[sp]],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(out_dir / "inventory.json", inv)
    atomic_json(status_file, {"phase": "prepare_completed", "splits": inv["splits"]})
    print(f"[train_hard_examples] Prepare completed successfully. Counts: {inv['splits']}")


def phase_mine(args, out_dir: Path, status_file: Path):
    inv_file = out_dir / "inventory.json"
    if not inv_file.is_file():
        raise FileNotFoundError(f"inventory.json not found in {out_dir}. Run prepare first.")
    if (out_dir / "mining.json").exists():
        raise FileExistsError(f"mining.json already exists in {out_dir}. Refusing overwrite.")
    with open(inv_file, "r", encoding="utf-8") as f:
        inv = json.load(f)
    validate_inventory(inv)

    _lock = acquire_gpu_workflow()
    import torch
    torch.set_num_threads(args.threads)
    from ultralytics import YOLO
    train_items = [it for it in inv["images"] if it["split"] == "train"]
    img_paths = [it["image_path"] for it in train_items]
    total_imgs = len(img_paths)
    expected_paths = {str(Path(p).resolve()) for p in img_paths}
    source_file = out_dir / "mining-source.txt"
    source_file.write_text("\n".join(Path(p).as_posix() for p in img_paths) + "\n", encoding="utf-8")

    preds_by_model = {}
    for m_key in ["yolov8", "yolo11"]:
        model = YOLO(str(SOURCE_WEIGHTS[m_key]))
        verify_model_names(model)
        atomic_json(status_file, {"phase": "mining", "model": m_key, "processed": 0, "total": total_imgs})
        print(f"[train_hard_examples] Predicting with {m_key} on {total_imgs} train images...")
        m_preds = {}
        # A path-list input eagerly opens every image; a text file streams batches.
        stream = model.predict(source=str(source_file), batch=args.batch, imgsz=640, conf=0.25, iou=0.7,
                               max_det=300, verbose=False, save=False, stream=True, device=args.device)
        for i, res in enumerate(stream):
            ip = str(Path(res.path).resolve())
            if ip not in expected_paths or ip in m_preds:
                raise ValueError(f"Unexpected or duplicate mining prediction path: {ip}")
            boxes_out = []
            if res.boxes is not None and len(res.boxes) > 0:
                for c_t, cf_t, xy in zip(res.boxes.cls, res.boxes.conf, res.boxes.xyxy):
                    boxes_out.append({"class_id": int(c_t.item()), "conf": round(float(cf_t.item()), 4),
                                      "box": [round(float(v), 2) for v in xy.tolist()]})
            m_preds[ip] = boxes_out
            cnt = i + 1
            if cnt % args.batch == 0 or cnt % 20 == 0 or cnt == total_imgs:
                atomic_json(status_file, {"phase": "mining", "model": m_key, "processed": cnt, "total": total_imgs})
                atomic_json(out_dir / "mining-progress.json", {"phase": "mining", "model": m_key, "processed": cnt, "total": total_imgs})
        if set(m_preds) != expected_paths:
            raise ValueError(f"Incomplete mining prediction coverage for {m_key}")
        preds_by_model[m_key] = m_preds

    write_sampling(args, out_dir, inv, preds_by_model)


def write_sampling(args, out_dir, inv, preds_by_model):
    train_items = [it for it in inv["images"] if it["split"] == "train"]
    inv_file, status_file = out_dir / "inventory.json", out_dir / "status.json"
    train_scores = {}
    for it in train_items:
        ip, w, h = str(Path(it["image_path"]).resolve()), it["width"], it["height"]
        gts = []
        for r in it["rows"]:
            cid, xc, yc, bw, bh = r[0], r[1], r[2], r[3], r[4]
            pw, ph = bw * w, bh * h
            gts.append({"class_id": int(cid), "box": [round((xc * w) - pw / 2.0, 2), round((yc * h) - ph / 2.0, 2),
                                                      round((xc * w) + pw / 2.0, 2), round((yc * h) + ph / 2.0, 2)]})
        pv8, py11 = preds_by_model["yolov8"].get(ip, []), preds_by_model["yolo11"].get(ip, [])
        sv8, st_v8 = score_detections(pv8, gts)
        sy11, st_y11 = score_detections(py11, gts)
        train_scores[ip] = {"merged_score": max(sv8, sy11), "v8_stats": st_v8, "y11_stats": st_y11,
                            "v8_preds": pv8, "y11_preds": py11, "gts": gts}

    cands = sorted([(ip, d) for ip, d in train_scores.items() if d["merged_score"] > 0],
                   key=lambda x: (-x[1]["merged_score"], x[0]))
    conflict_count = lambda d: max(d["v8_stats"]["conflicts"], d["y11_stats"]["conflicts"])
    missed_count = lambda d: max(d["v8_stats"]["missing_hat"], d["y11_stats"]["missing_hat"])
    negatives = sorted([(ip, d) for ip, d in cands if conflict_count(d) > 0],
                       key=lambda item: (-conflict_count(item[1]), -item[1]["merged_score"], item[0]))
    selected_hard = [ip for ip, _ in negatives[:math.ceil(0.75 * args.max_hard)]]
    selected_set = set(selected_hard)
    # Preserve positive hard examples while prioritizing wrong helmets on bare heads.
    for candidates in ([item for item in cands if missed_count(item[1]) > 0], cands):
        for ip, _ in candidates:
            if len(selected_hard) >= args.max_hard:
                break
            if ip not in selected_set:
                selected_hard.append(ip)
                selected_set.add(ip)
    train_list = [Path(it["image_path"]).resolve().as_posix() for it in train_items]
    for _ in range(args.extra_repeats):
        for ip in selected_hard:
            train_list.append(Path(ip).resolve().as_posix())

    train_txt_p = out_dir / "train.txt"
    train_txt_p.write_text("\n".join(train_list) + "\n", encoding="utf-8")
    dataset_yaml_p = out_dir / "dataset.yaml"
    with open(dataset_yaml_p, "w", encoding="utf-8") as f:
        yaml.dump({"train": train_txt_p.resolve().as_posix(), "val": Path(inv["val_dir"]).resolve().as_posix(),
                   "test": Path(inv["test_dir"]).resolve().as_posix(), "names": {0: "hat", 1: "person"}},
                  f, default_flow_style=False, sort_keys=False)

    make_contact_sheet(out_dir, selected_hard, train_scores)
    atomic_json(out_dir / "mining-predictions.json", train_scores)
    mining_data = {
        "caution": "Unmatched detections are potential errors relative to labels, not manually verified truth.",
        "provenance": {"inventory_hash": sha256_file(inv_file),
                       "source_weights": {k: sha256_file(v) for k, v in SOURCE_WEIGHTS.items()},
                       "max_hard": args.max_hard, "extra_repeats": args.extra_repeats},
        "counts": {"original_train": len(train_items), "hard_candidates": len(cands),
                   "selected_hard": len(selected_hard), "total_sampled": len(train_list),
                   "selected_conflict_images": sum(conflict_count(train_scores[ip]) > 0 for ip in selected_hard),
                   "selected_missed_hat_images": sum(missed_count(train_scores[ip]) > 0 for ip in selected_hard)},
        "hashes": {"train_txt": sha256_file(train_txt_p), "dataset_yaml": sha256_file(dataset_yaml_p)},
        "selected_hard_images": selected_hard,
        "scores": {ip: {"merged": d["merged_score"], "v8": d["v8_stats"], "y11": d["y11_stats"]}
                   for ip, d in train_scores.items()},
    }
    atomic_json(out_dir / "mining.json", mining_data)
    atomic_json(status_file, {"phase": "mining_completed", "selected_count": len(selected_hard), "total_sampled": len(train_list)})
    print(f"[train_hard_examples] Mining completed. Selected {len(selected_hard)} hard images.")


class KnownBareHeadOcclusion:
    """Procedural occluders on known bare heads, never over annotated helmets."""

    def __init__(self, probability=0.35):
        self.probability = probability
        self.seen = 0
        self.applied = 0
        self.coverage_sum = 0.0

    def __call__(self, labels):
        import cv2
        import numpy as np
        self.seen += 1
        if np.random.random() >= self.probability:
            return labels
        image = labels["img"]
        height, width = image.shape[:2]
        instances = deepcopy(labels["instances"])
        instances.convert_bbox("xyxy")
        if instances.normalized:
            instances.denormalize(width, height)
        boxes = instances.bboxes
        classes = np.asarray(labels["cls"]).reshape(-1)
        candidates = np.flatnonzero(classes == 1)
        if not len(candidates):
            return labels
        helmets = boxes[classes == 0]
        for idx in np.random.permutation(candidates)[:12]:
            x1, y1, x2, y2 = boxes[idx]
            bw, bh = x2 - x1, y2 - y1
            if min(bw, bh) < 24:
                continue
            left = max(0, int(x1 - 0.08 * bw))
            right = min(width, int(np.ceil(x2 + 0.08 * bw)))
            top = max(0, int(y1))
            bottom = min(height, int(np.ceil(y1 + np.random.uniform(0.65, 0.90) * bh)))
            if right <= left or bottom <= top:
                continue
            if any(min(right, h[2]) > max(left, h[0]) and min(bottom, h[3]) > max(top, h[1])
                   for h in helmets):
                continue
            mask = np.zeros((height, width), dtype=np.uint8)
            inset = int(np.random.uniform(0, 0.08) * (right - left))
            polygon = np.array([[left, top], [right - 1, top],
                                [right - 1 - inset, bottom - 1], [left + inset, bottom - 1]])
            cv2.fillPoly(mask, [polygon], 255)
            hx1, hy1 = max(0, int(x1)), max(0, int(y1))
            hx2, hy2 = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
            area = (hx2 - hx1) * (hy2 - hy1)
            coverage = np.count_nonzero(mask[hy1:hy2, hx1:hx2]) / max(1, area)
            if not 0.60 <= coverage <= 0.93:
                continue
            roi = image[top:bottom, left:right]
            color = np.random.randint(30, 235, size=(1, 1, 3))
            texture = np.clip(color + np.random.normal(0, 14, roi.shape), 0, 255).astype(np.uint8)
            texture[::max(2, int(bh * 0.06))] = np.clip(color - 25, 0, 255).astype(np.uint8)
            output = dict(labels)
            output["img"] = image.copy()
            patch_mask = mask[top:bottom, left:right] > 0
            output["img"][top:bottom, left:right][patch_mask] = texture[patch_mask]
            self.applied += 1
            self.coverage_sum += float(coverage)
            return output
        return labels


def phase_train(args, out_dir: Path, status_file: Path):
    if not args.model or args.model not in ("yolov8", "yolo11"):
        raise ValueError("--model (yolov8 or yolo11) is required for train phase")
    if args.workers != 0:
        raise ValueError("Strong head occlusion requires --workers 0 for reproducible local accounting")
    for req in ["inventory.json", "mining.json", "train.txt", "dataset.yaml"]:
        if not (out_dir / req).is_file():
            raise FileNotFoundError(f"Prerequisite missing: {out_dir / req}")

    with open(out_dir / "inventory.json", "r", encoding="utf-8") as f:
        inv = json.load(f)
    validate_inventory(inv)
    with open(out_dir / "mining.json", "r", encoding="utf-8") as f:
        m_data = json.load(f)
    if sha256_file(out_dir / "inventory.json") != m_data["provenance"]["inventory_hash"]:
        raise ValueError("inventory.json sha256 mismatch with mining.json")
    if sha256_file(out_dir / "train.txt") != m_data["hashes"]["train_txt"]:
        raise ValueError("train.txt sha256 mismatch with mining.json")
    if sha256_file(out_dir / "dataset.yaml") != m_data["hashes"]["dataset_yaml"]:
        raise ValueError("dataset.yaml sha256 mismatch with mining.json")

    init_pt = SOURCE_WEIGHTS[args.model]
    if sha256_file(init_pt) != inv["weights_hashes"][args.model]:
        raise ValueError(f"Source weight hash mismatch for {args.model}")

    run_name = f"hard_{out_dir.name}_{args.model}"
    if (ROOT / "runs" / run_name).exists():
        raise FileExistsError(f"Run directory runs/{run_name} already exists. Refusing overwrite.")
    report_file = out_dir / f"train-{args.model}.json"
    if report_file.exists():
        raise FileExistsError(f"Train report {report_file} already exists. Refusing overwrite.")

    _lock = acquire_gpu_workflow()
    import torch
    torch.set_num_threads(args.threads)
    if args.disable_cudnn:
        torch.backends.cudnn.enabled = False

    h_before = sha256_file(init_pt)
    from ultralytics import YOLO
    model = YOLO(str(init_pt))
    verify_model_names(model)
    occlusion = KnownBareHeadOcclusion()

    def install_occlusion(trainer):
        dataset = trainer.train_loader.dataset

        def attach():
            transforms = dataset.transforms.transforms
            if not any(isinstance(t, KnownBareHeadOcclusion) for t in transforms):
                index = next((i for i, t in enumerate(transforms) if type(t).__name__ == "Format"), None)
                if index is None:
                    raise RuntimeError("Cannot insert head occlusion before dataset Format transform")
                transforms.insert(index, occlusion)
        attach()
        original_close = dataset.close_mosaic

        def close_mosaic(hyp):
            original_close(hyp)
            attach()
        dataset.close_mosaic = close_mosaic

    model.add_callback("on_train_start", install_occlusion)

    def on_fit_epoch_end(trainer):
        ep = int(getattr(trainer, "epoch", 0)) + 1
        raw_m = getattr(trainer, "metrics", {}) or {}
        clean_m = {str(k): _clean_float(v) for k, v in raw_m.items() if _clean_float(v) is not None}
        atomic_json(status_file, {"phase": "training", "model": args.model, "epoch": ep,
                                  "total": args.epochs, "run": run_name, "last_metrics": clean_m})
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)

    train_settings = dict(
        data=str((out_dir / "dataset.yaml").resolve()), epochs=args.epochs,
        batch=args.batch, imgsz=640, device=args.device, workers=args.workers,
        optimizer="AdamW", lr0=0.0002, lrf=0.1, seed=42, deterministic=True,
        patience=args.epochs, warmup_epochs=1, project=str((ROOT / "runs").resolve()),
        name=run_name, exist_ok=False, resume=False, cache=False, plots=True,
        save=True, save_period=-1, amp=False, mosaic=0.1, close_mosaic=3,
        fliplr=0.5, degrees=5.0, translate=0.1, scale=0.3,
        hsv_h=0.015, hsv_s=0.5, hsv_v=0.4,
    )
    print(f"[train_hard_examples] Starting train {run_name} for {args.epochs} epochs...")
    atomic_json(status_file, {"phase": "training", "model": args.model, "epoch": 0,
                              "total": args.epochs, "run": run_name})
    train_result = model.train(**train_settings)

    h_after = sha256_file(init_pt)
    if h_before != h_after:
        raise RuntimeError(f"Source checkpoint mutated! {init_pt}")
    best_pt = (ROOT / "runs" / run_name / "weights" / "best.pt").resolve()
    if not best_pt.is_file():
        raise FileNotFoundError(f"Trained best weights not found: {best_pt}")

    trainer = getattr(model, "trainer", None)
    recorded_epoch = getattr(trainer, "epoch", None)
    if recorded_epoch is None or int(recorded_epoch) < 0:
        raise RuntimeError("Trainer did not record a completed epoch")
    actual_epochs = int(recorded_epoch) + 1
    raw_res = getattr(train_result, "results_dict", None)
    if not isinstance(raw_res, dict):
        raw_res = getattr(trainer, "metrics", {}) or {}
    clean_res = {str(k): _clean_float(v) for k, v in raw_res.items() if _clean_float(v) is not None}
    best_hash = sha256_file(best_pt)

    train_report = {
        "model": args.model, "run_name": run_name, "source_weights": str(init_pt),
        "source_sha256": h_before, "source_verified_unchanged": True,
        "best_weights": str(best_pt), "best_sha256": best_hash,
        "completed_epochs": actual_epochs, "total_epochs": args.epochs,
        "training_settings": train_settings, "results_dict": clean_res,
        "scope": "Separate hard-example finetune; does not complete historical baseline epochs.",
        "strong_head_occlusion": {"synthetic": True, "only_known_class": 1,
                                  "probability": occlusion.probability, "seen": occlusion.seen,
                                  "applied": occlusion.applied,
                                  "mean_head_coverage": (occlusion.coverage_sum / occlusion.applied
                                                         if occlusion.applied else None)},
    }
    atomic_json(report_file, train_report)
    atomic_json(status_file, {"phase": "model_completed", "model": args.model, "run": run_name,
                              "completed_epochs": actual_epochs, "best_sha256": best_hash})
    print(f"[train_hard_examples] Training completed for {run_name}.")


def main():
    parser = argparse.ArgumentParser(description="Hard-example mining & paired YOLO finetune CLI")
    parser.add_argument("--phase", choices=["prepare", "mine", "train"], required=True)
    parser.add_argument("--out", type=str, required=True, help="Output dir inside docs/model-quality")
    parser.add_argument("--dataset", type=str, default="datasets/shwd_construction_occlusion_v3/data.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-hard", type=int, default=256)
    parser.add_argument("--extra-repeats", type=int, default=2)
    parser.add_argument("--disable-cudnn", action="store_true", default=False)
    parser.add_argument("--model", choices=["yolov8", "yolo11"], default=None)
    args = parser.parse_args()

    if args.threads <= 0 or args.batch <= 0 or args.epochs <= 0:
        raise ValueError("epochs, batch, and threads must be positive")
    if args.workers < 0 or args.max_hard <= 0 or args.extra_repeats <= 0:
        raise ValueError("workers must be >= 0; max-hard and extra-repeats must be > 0")
    if args.phase == "train" and not args.model:
        raise ValueError("--model (yolov8 or yolo11) is required for train phase")

    out_raw = Path(args.out)
    docs_mq = (ROOT / "docs" / "model-quality").resolve()
    out_dir = out_raw.resolve() if out_raw.is_absolute() else (
        (ROOT / out_raw).resolve() if "docs" in out_raw.parts else (docs_mq / out_raw).resolve())

    try:
        if str(out_dir.relative_to(docs_mq)) in (".", ".."):
            raise ValueError
        out_dir.relative_to(ROOT)
    except ValueError:
        raise ValueError(f"--out must resolve to a directory inside docs/model-quality, got: {out_dir}")

    ds_p = Path(args.dataset)
    ds_p = ds_p if ds_p.is_absolute() else (ROOT / ds_p).resolve()
    status_file = out_dir / "status.json"
    try:
        if args.phase == "prepare":
            phase_prepare(args, out_dir, ds_p, status_file)
        elif args.phase == "mine":
            phase_mine(args, out_dir, status_file)
        elif args.phase == "train":
            phase_train(args, out_dir, status_file)
    except Exception as e:
        if out_dir.exists():
            atomic_json(status_file, {"phase": "failed", "error": str(e),
                                      "exception": repr(e), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
