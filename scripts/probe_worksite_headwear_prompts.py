"""Offline diagnostic CLI probing worksite headwear prompts across GT crops.

Evaluates semantic margins of construction hardhat descriptions against matched-context
negative headwear categories (conical straw hat, soft wide-brim work hat, ordinary fabric cap,
motorcycle helmet, bare head) across multi-context box expansions on known ground-truth crops.

GT crop semantic diagnostics only; not detection outputs and not app configuration.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Sequence

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import load_robust_resources
from backend.helmet_verifier import _get_clip_module
from backend.supervised_head import sanitize_box

PROMPTS: dict[str, Any] = {
    "positive": [
        "a photo of a construction worker on a worksite wearing an industrial safety hardhat on their head",
        "a photo of a worksite builder wearing a protective construction safety helmet on their head",
        "a photo of a construction site worker wearing a hard plastic protective safety hardhat",
        "a close up photo of a worker on a job site wearing an industrial construction safety helmet",
    ],
    "negative": {
        "conical_straw_hat": [
            "a photo of a worker on a worksite wearing a conical Asian straw leaf hat on their head",
            "a photo of a construction laborer wearing a traditional pointed conical sun hat on their head",
            "a photo of an outdoor site worker wearing a non-safety conical bamboo straw hat",
            "a photo of a person on a job site wearing a conical straw sun hat instead of a safety helmet",
        ],
        "soft_wide_brim_work_hat": [
            "a photo of a construction worker on a worksite wearing a soft fabric wide-brim sun bucket hat",
            "a photo of an outdoor site laborer wearing a flexible wide-brimmed cloth work hat on their head",
            "a photo of a worker on a job site wearing a soft boonie sun hat without protective safety shell",
            "a photo of a construction worker wearing a floppy wide brim sun shade fabric hat on their head",
        ],
        "ordinary_fabric_cap": [
            "a photo of a worker on a worksite wearing an ordinary soft fabric baseball cap",
            "a photo of a construction site laborer wearing a casual cloth cap on their head",
            "a photo of an outdoor worker wearing an ordinary fabric baseball hat without a hardhat",
            "a photo of a person on a worksite wearing a soft cloth visor cap instead of a safety helmet",
        ],
        "motorcycle_helmet": [
            "a photo of a person near a worksite wearing a motorcycle riding crash helmet on their head",
            "a photo of an outdoor worker wearing a motorbike road riding helmet instead of a construction hardhat",
            "a photo of a person on a job site wearing a full-face or open-face motorcycle scooter helmet",
            "a photo of a delivery person at a construction site wearing a two-wheeled vehicle motorbike helmet",
        ],
        "bare_head": [
            "a photo of a construction worker on a worksite with a bare uncovered head and visible hair",
            "a photo of an outdoor site laborer working with no safety helmet or hat on their head",
            "a photo of a person on a job site with an exposed bare head wearing no protective headwear",
            "a photo of a worker on a construction site with an uncovered head and no hard hat",
        ],
    },
}

EXPANSIONS: list[float] = [0.0, 0.12, 0.25, 0.45]
BATCH_SIZE: int = 16


def _compute_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _calc_stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "min": None, "median": None, "max": None}
    s = sorted(values)
    med = round(float(statistics.median(s)), 6)
    return {
        "count": len(s),
        "min": round(min(s), 6),
        "median": med,
        "max": round(max(s), 6),
    }


def encode_text_prototypes(
    encoder: Any,
    tokenize_fn: Any,
    device: str,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Encode prompt strings into normalized positive and category-mean prototypes."""
    with torch.inference_mode():
        pos_tokens = tokenize_fn(PROMPTS["positive"])
        if isinstance(pos_tokens, torch.Tensor):
            pos_tokens = pos_tokens.to(device)
        pos_embeds = encoder.encode_text(pos_tokens).float()
        if not torch.all(torch.isfinite(pos_embeds)):
            raise ValueError("CLIP text encoding produced non-finite features for positive prompts")
        pos_norms = pos_embeds.norm(dim=-1, keepdim=True)
        if torch.any(pos_norms == 0) or not torch.all(torch.isfinite(pos_norms)):
            raise ValueError("Positive prompt embeddings have zero or non-finite norm")
        norm_pos = pos_embeds / pos_norms
        mean_pos = norm_pos.mean(dim=0, keepdim=True)
        mean_pos_norm = mean_pos.norm(dim=-1, keepdim=True)
        if torch.any(mean_pos_norm == 0) or not torch.all(torch.isfinite(mean_pos_norm)):
            raise ValueError("Positive prototype mean has zero or non-finite norm")
        pos_proto = (mean_pos / mean_pos_norm).to(device)

        neg_protos: dict[str, torch.Tensor] = {}
        for cat, cat_prompts in PROMPTS["negative"].items():
            cat_tokens = tokenize_fn(cat_prompts)
            if isinstance(cat_tokens, torch.Tensor):
                cat_tokens = cat_tokens.to(device)
            cat_embeds = encoder.encode_text(cat_tokens).float()
            if not torch.all(torch.isfinite(cat_embeds)):
                raise ValueError(f"CLIP text encoding produced non-finite features for negative category '{cat}'")
            cat_norms = cat_embeds.norm(dim=-1, keepdim=True)
            if torch.any(cat_norms == 0) or not torch.all(torch.isfinite(cat_norms)):
                raise ValueError(f"Negative category '{cat}' prompt embeddings have zero or non-finite norm")
            norm_cat = cat_embeds / cat_norms
            mean_cat = norm_cat.mean(dim=0, keepdim=True)
            mean_cat_norm = mean_cat.norm(dim=-1, keepdim=True)
            if torch.any(mean_cat_norm == 0) or not torch.all(torch.isfinite(mean_cat_norm)):
                raise ValueError(f"Negative prototype mean for category '{cat}' has zero or non-finite norm")
            neg_protos[cat] = (mean_cat / mean_cat_norm).to(device)

    return pos_proto, neg_protos


def resolve_image_path(raw_path: str, ann_dir: Path) -> Path:
    """Resolve image path relative to annotations directory or project ROOT."""
    candidate = Path(raw_path)
    if candidate.is_absolute() and candidate.is_file():
        return candidate.resolve()
    from_ann = (ann_dir / candidate).resolve()
    if from_ann.is_file():
        return from_ann
    from_root = (ROOT / candidate).resolve()
    if from_root.is_file():
        return from_root
    raise FileNotFoundError(f"Source image not found for entry '{raw_path}' (checked {from_ann} and {from_root})")


def run_probe(annotations_path: Path, output_path: Path, device: str = "cpu") -> None:
    """Run worksite headwear prompt diagnostics on annotated ground-truth crops."""
    if output_path.exists():
        raise FileExistsError(f"Output file already exists (refusing to overwrite): {output_path}")

    if not annotations_path.is_file():
        raise FileNotFoundError(f"Annotations file not found: {annotations_path}")

    ann_bytes = annotations_path.read_bytes()
    annotation_hash = _compute_sha256(ann_bytes)
    ann_data = json.loads(ann_bytes.decode("utf-8"))

    if not isinstance(ann_data, dict) or not isinstance(ann_data.get("cases"), dict) or not ann_data["cases"]:
        raise ValueError("Annotations must contain a nonempty cases mapping")
    cases = ann_data["cases"]

    prompts_canonical = json.dumps(PROMPTS, sort_keys=True)
    prompts_sha256 = _compute_sha256(prompts_canonical.encode("utf-8"))

    head_params, encoder, preprocess = load_robust_resources(device)
    clip_mod = _get_clip_module(ROOT)
    tokenize_fn = clip_mod.tokenize

    encoder_sha256 = str(head_params.get("encoder_sha256", "")).lower()

    pos_proto, neg_protos = encode_text_prototypes(encoder, tokenize_fn, device)

    ann_dir = annotations_path.parent
    case_results: list[dict[str, Any]] = []

    m12_label0_by_cat: dict[str, list[float]] = {cat: [] for cat in PROMPTS["negative"]}
    m12_label1_by_cat: dict[str, list[float]] = {cat: [] for cat in PROMPTS["negative"]}
    m12_label0_min_margin: list[float] = []
    m12_label1_min_margin: list[float] = []

    total_objects_scanned = 0
    total_crops_evaluated = 0
    malformed_objects_rejected = 0

    for case_idx, (case_id, case) in enumerate(cases.items()):
        if not isinstance(case, dict):
            continue
        raw_img = case.get("image")
        if not isinstance(raw_img, str) or not raw_img.strip():
            continue

        img_path = resolve_image_path(raw_img, ann_dir)
        img_sha256 = _file_sha256(img_path)

        with Image.open(img_path) as opened_img:
            if opened_img.mode != "RGB":
                image = opened_img.convert("RGB")
            else:
                image = opened_img.copy()

        img_w, img_h = image.width, image.height
        objects = case.get("objects", [])
        if not isinstance(objects, Sequence):
            continue

        case_obj_results: list[dict[str, Any]] = []

        # Prepare crops for all valid objects in this case
        crop_queue: list[dict[str, Any]] = []
        for obj in objects:
            if not isinstance(obj, dict):
                malformed_objects_rejected += 1
                continue
            raw_cid = obj.get("classId", obj.get("class_id"))
            if isinstance(raw_cid, bool) or raw_cid not in (0, 1):
                continue
            class_id = int(raw_cid)
            box = obj.get("box")
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                malformed_objects_rejected += 1
                continue
            try:
                coords = [float(v) for v in box]
            except (TypeError, ValueError):
                malformed_objects_rejected += 1
                continue
            if not all(math.isfinite(v) for v in coords):
                malformed_objects_rejected += 1
                continue
            x1, y1, x2, y2 = coords
            if x2 <= x1 or y2 <= y1 or x1 < 0.0 or y1 < 0.0 or x2 > img_w or y2 > img_h:
                malformed_objects_rejected += 1
                continue

            obj_id = obj.get("id", f"case_{case_idx}_obj_{len(case_obj_results)}")
            total_objects_scanned += 1

            for exp in EXPANSIONS:
                crop_box = sanitize_box(coords, img_w, img_h, min_side=1, crop_expansion=exp)
                if crop_box is None:
                    continue
                crop_img = image.crop(crop_box)
                crop_queue.append({
                    "objId": obj_id,
                    "classId": class_id,
                    "box": coords,
                    "expansion": exp,
                    "cropBox": list(crop_box),
                    "cropImg": crop_img,
                })

        # Process crops in batches of BATCH_SIZE
        object_contexts_map: dict[str, dict[str, Any]] = {}
        object_meta_map: dict[str, dict[str, Any]] = {}

        for b_start in range(0, len(crop_queue), BATCH_SIZE):
            chunk = crop_queue[b_start : b_start + BATCH_SIZE]
            tensors = torch.stack([preprocess(item["cropImg"]) for item in chunk]).to(device)
            with torch.inference_mode():
                feats = encoder.encode_image(tensors).float()
                if not torch.all(torch.isfinite(feats)):
                    raise ValueError("CLIP image encoder produced non-finite features during probe")
                norms = feats.norm(dim=-1, keepdim=True)
                if torch.any(norms == 0) or not torch.all(torch.isfinite(norms)):
                    raise ValueError("Image crop features have zero or non-finite norm")
                feats_l2 = feats / norms

                for item_idx, item in enumerate(chunk):
                    f_vec = feats_l2[item_idx : item_idx + 1]  # shape [1, 512]
                    pos_cos = float(torch.matmul(f_vec, pos_proto.T).item())
                    if not math.isfinite(pos_cos):
                        raise ValueError("Non-finite positive cosine computed")

                    cat_cosines: dict[str, float] = {}
                    cat_margins: dict[str, float] = {}
                    for cat, c_proto in neg_protos.items():
                        c_cos = float(torch.matmul(f_vec, c_proto.T).item())
                        if not math.isfinite(c_cos):
                            raise ValueError(f"Non-finite cosine computed for category '{cat}'")
                        cat_cosines[cat] = round(c_cos, 6)
                        cat_margins[cat] = round(pos_cos - c_cos, 6)

                    top_cat = max(cat_cosines.keys(), key=lambda c: cat_cosines[c])
                    top_neg_cos = cat_cosines[top_cat]
                    min_margin = cat_margins[top_cat]

                    oid = str(item["objId"])
                    if oid not in object_meta_map:
                        object_meta_map[oid] = {
                            "id": item["objId"],
                            "classId": item["classId"],
                            "box": item["box"],
                        }
                        object_contexts_map[oid] = {}

                    exp_key = f"{item['expansion']:.2f}"
                    object_contexts_map[oid][exp_key] = {
                        "expansion": item["expansion"],
                        "cropBox": item["cropBox"],
                        "positiveCosine": round(pos_cos, 6),
                        "categoryCosines": cat_cosines,
                        "categoryMargins": cat_margins,
                        "topNegativeCategory": top_cat,
                        "topNegativeCosine": top_neg_cos,
                        "minMargin": min_margin,
                    }
                    total_crops_evaluated += 1

                    # Track context 0.12 margins for summary statistics
                    if math.isclose(item["expansion"], 0.12, abs_tol=1e-4):
                        if item["classId"] == 0:
                            for cat in cat_margins:
                                m12_label0_by_cat[cat].append(cat_margins[cat])
                            m12_label0_min_margin.append(min_margin)
                        elif item["classId"] == 1:
                            for cat in cat_margins:
                                m12_label1_by_cat[cat].append(cat_margins[cat])
                            m12_label1_min_margin.append(min_margin)

        for oid, meta in object_meta_map.items():
            case_obj_results.append({
                **meta,
                "contexts": object_contexts_map[oid],
            })

        case_results.append({
            "case": case_id,
            "image": raw_img,
            "resolvedPath": str(img_path),
            "imageSha256": img_sha256,
            "width": img_w,
            "height": img_h,
            "objects": case_obj_results,
        })

    if total_objects_scanned == 0 or total_crops_evaluated == 0:
        raise ValueError("No valid annotated objects were evaluated; refusing an empty diagnostic")

    # Build per-category summary for context 0.12
    summary_by_category: dict[str, Any] = {}
    for cat in PROMPTS["negative"]:
        l0_vals = m12_label0_by_cat[cat]
        l1_vals = m12_label1_by_cat[cat]
        summary_by_category[cat] = {
            "label0": {
                **_calc_stats(l0_vals),
                "nonNegativeMarginCount": sum(1 for m in l0_vals if m >= 0.0),
            },
            "label1": {
                **_calc_stats(l1_vals),
                "negativeMarginCount": sum(1 for m in l1_vals if m < 0.0),
            },
        }

    overall_min_margin_summary = {
        "label0": {
            **_calc_stats(m12_label0_min_margin),
            "nonNegativeMarginCount": sum(1 for m in m12_label0_min_margin if m >= 0.0),
        },
        "label1": {
            **_calc_stats(m12_label1_min_margin),
            "negativeMarginCount": sum(1 for m in m12_label1_min_margin if m < 0.0),
        },
    }

    output_payload = {
        "protocol": "worksite-headwear-prompt-probe-v1",
        "provenance": {
            "annotationPath": str(annotations_path.resolve()),
            "annotationHash": annotation_hash,
            "encoderSha256": encoder_sha256,
            "promptsSha256": prompts_sha256,
            "device": device,
            "contextExpansions": EXPANSIONS,
            "prompts": PROMPTS,
        },
        "diagnostics": {
            "totalCases": len(case_results),
            "totalObjectsScanned": total_objects_scanned,
            "totalCropsEvaluated": total_crops_evaluated,
            "malformedObjectsRejected": malformed_objects_rejected,
            "contextEvaluatedForSummary": 0.12,
            "decisionThreshold": 0.0,
            "thresholdNote": "decision threshold explicitly zero is an exploratory diagnostic, not calibrated",
            "summaryByNegativeCategory": summary_by_category,
            "overallMinMarginSummary": overall_min_margin_summary,
        },
        "limitations": [
            "AI partial annotations; annotations support only reviewed regions, not global accuracy",
            "Crops use known ground-truth locations rather than detector candidate proposals",
            "Evaluated on seen development photos outside frozen Train/Val/Test sets",
            "No Test cohort evaluation and no deployment certification",
            "GT crop semantic diagnostics only; does not represent full-frame detection outputs",
        ],
        "cases": case_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline diagnostic CLI probing worksite headwear prompts across GT crops."
    )
    parser.add_argument("--annotations", required=True, type=Path, help="Path to input annotations JSON file")
    parser.add_argument("--output", required=True, type=Path, help="Path to output JSON file (must not exist)")
    parser.add_argument("--device", default="cpu", help="Device to use: cpu or cuda:0 (default: cpu)")
    args = parser.parse_args()

    run_probe(args.annotations, args.output, device=args.device)


if __name__ == "__main__":
    main()
