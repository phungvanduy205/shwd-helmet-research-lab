"""Train a head-vs-background crop gate using only the existing Train/Val split."""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
from PIL import Image

from backend.head_presence import PROMPTS, normalize_features
from backend.helmet_verifier import _get_clip_module
from backend.supervised_head import load_clip_encoder, predict_prob, yolo_to_xyxy
from scripts.train_supervised_head import atomic_json, resolve_bounded_path, train_logistic_head

ROOT = Path(__file__).resolve().parents[1]


def intersects(a, b, padding=2):
    return min(a[2], b[2] + padding) > max(a[0], b[0] - padding) and min(a[3], b[3] + padding) > max(a[1], b[1] - padding)


def sample_split(dataset, manifest, split, limit, seed):
    """GT heads are positive; background patches must avoid every annotated head."""
    rng = random.Random(seed)
    rows = [row for row in manifest if row["split"] == split]
    rng.shuffle(rows)
    pools = {0: [], 1: []}
    for row in rows:
        image_path = resolve_bounded_path(dataset, row["output_image"])
        label_path = resolve_bounded_path(dataset, row["output_label"])
        if split not in image_path.parts or split not in label_path.parts:
            raise ValueError("Manifest split/path disagreement")
        with Image.open(image_path) as image:
            width, height = image.size
        boxes = []
        for line in label_path.read_text().splitlines():
            fields = line.split()
            if len(fields) != 5:
                raise ValueError("Invalid YOLO annotation")
            values = list(map(float, fields))
            if values[0] not in (0, 1) or not all(math.isfinite(v) for v in values):
                raise ValueError("Invalid SHWD class or coordinates")
            box = yolo_to_xyxy(values[1], values[2], values[3], values[4], width, height)
            if box is None:
                continue
            boxes.append(list(box))
        selected = list(boxes)
        rng.shuffle(selected)
        for box in selected[:4]:
            side = min(box[2] - box[0], box[3] - box[1])
            if not 5 <= side <= 120 or len(pools[0]) >= limit:
                continue
            pools[0].append({"image": row["output_image"], "id": row["id"],
                             "split": split, "box": box, "label": 0, "source": "annotated_head"})
        candidates = []
        for box in selected[:5]:
            x1, y1, x2, y2 = box
            w, h = x2 - x1, y2 - y1
            candidates.extend([[x1 - .25*w, y2 + 3, x2 + .25*w, y2 + 3 + 1.5*h],
                               [x1, y2 + 1.5*h, x2, y2 + 2.5*h]])
        for _ in range(12):
            side = rng.uniform(8, min(100, width, height))
            left, top = rng.uniform(0, max(0, width-side)), rng.uniform(0, max(0, height-side))
            candidates.append([left, top, left+side, top+side])
        rng.shuffle(candidates)
        count = 0
        for box in candidates:
            box = [max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3])]
            if min(box[2]-box[0], box[3]-box[1]) < 5 or any(intersects(box, gt) for gt in boxes):
                continue
            if len(pools[1]) >= limit or count >= 3:
                break
            pools[1].append({"image": row["output_image"], "id": row["id"],
                             "split": split, "box": box, "label": 1, "source": "head_excluded_background"})
            count += 1
        if all(len(pools[c]) >= limit for c in (0, 1)):
            break
    if any(len(pools[c]) < limit for c in (0, 1)):
        raise ValueError("Insufficient crops for requested balanced sampling")
    return pools[0] + pools[1]


def gate_metrics(labels, accepted):
    labels = labels.bool()
    positive = ~labels
    return {"heads": int(positive.sum()), "background": int(labels.sum()),
            "headRecall": float(accepted[positive].float().mean()),
            "backgroundRejection": float((~accepted[labels]).float().mean()),
            "missedHeads": int((~accepted[positive]).sum()),
            "falseHeads": int(accepted[labels].sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-per-class", type=int, default=1000)
    parser.add_argument("--val-per-class", type=int, default=400)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite a training run")
    args.output.mkdir(parents=True)
    torch.set_num_threads(4)
    dataset = ROOT / "datasets/shwd_9000_v6"
    manifest_path = dataset / "reports/split_manifest.csv"
    # Test rows are excluded before reading any image or label.
    manifest = [row for row in csv.DictReader(manifest_path.open(encoding="utf-8"))
                if row["split"] in ("train", "val")]
    records = {split: sample_split(dataset, manifest, split, limit, seed)
               for split, limit, seed in (("train", args.train_per_class, 812), ("val", args.val_per_class, 931))}
    if {r["image"] for r in records["train"]} & {r["image"] for r in records["val"]}:
        raise ValueError("Train/Val overlap")
    atomic_json(args.output / "crops.json", records)
    encoder, preprocess, encoder_sha, _ = load_clip_encoder(ROOT, device="cpu")
    features, labels = {}, {}
    start = time.perf_counter()
    for split, samples in records.items():
        chunks = []
        for offset in range(0, len(samples), 32):
            tensors = []
            for record in samples[offset:offset+32]:
                with Image.open(dataset / record["image"]) as image:
                    tensors.append(preprocess(image.convert("RGB").crop(record["box"])))
            with torch.inference_mode():
                chunks.append(normalize_features(encoder.encode_image(torch.stack(tensors)).float()))
            print(split, min(offset+32, len(samples)), "/", len(samples), flush=True)
        features[split] = torch.cat(chunks)
        labels[split] = torch.tensor([r["label"] for r in samples])
    coefficients, bias, training_seconds = train_logistic_head(features["train"], labels["train"], steps=600, lr=.03, weight_decay=.001, seed=812)
    probabilities = torch.tensor(predict_prob(features["val"], coefficients, bias))
    clip = _get_clip_module(ROOT)
    with torch.inference_mode():
        prototypes = torch.stack([normalize_features(normalize_features(encoder.encode_text(clip.tokenize(texts)).float()).mean(0))
                                  for texts in PROMPTS.values()])
        scores = features["val"] @ prototypes.T
        legacy = gate_metrics(labels["val"], scores[:, 0] > scores[:, 1:].max(1).values)
    candidates = []
    for threshold in [i/1000 for i in range(1, 1000)]:
        metrics = gate_metrics(labels["val"], probabilities >= threshold)
        if metrics["headRecall"] >= max(.98, legacy["headRecall"]):
            candidates.append((metrics["backgroundRejection"], threshold, metrics))
    if not candidates:
        raise ValueError("No threshold meets validation head-recall gate")
    _, threshold, metrics = max(candidates, key=lambda row: (row[0], row[1]))
    manifest_sha = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    crop_sha = hashlib.sha256((args.output / "crops.json").read_bytes()).hexdigest()
    profile = {"protocol": "head-presence-logistic-clip-v1", "scope": "Train/Val candidate only; not independent Test",
               "encoderSha256": encoder_sha, "manifestSha256": manifest_sha, "cropManifestSha256": crop_sha,
               "coefficients": coefficients, "bias": bias, "threshold": threshold,
               "selection": "maximum background rejection subject to Val head recall >= max(0.98, legacy)",
               "legacyVal": legacy, "candidateVal": metrics,
               "eligible": metrics["backgroundRejection"] >= legacy["backgroundRejection"],
               "counts": {split: len(samples) for split, samples in records.items()},
               "trainingSeconds": training_seconds, "elapsedSeconds": time.perf_counter()-start,
               "negativeAnnotationLimit": "Negatives are inferred from nonoverlap with source labels; incomplete source labels can introduce label noise."}
    atomic_json(args.output / "head-presence.json", profile)
    torch.save({"features": features, "labels": labels}, args.output / "features.pt")
    print(json.dumps({k: v for k, v in profile.items() if k != "coefficients"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
