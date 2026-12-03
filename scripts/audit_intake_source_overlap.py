"""Audit intake overlap without importing data or treating filenames as identity."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_roboflow_hard_hats import compute_hashes

PENDING = "pending-full-visual-semantic-scene-review"


def canonical_source_name(value):
    if not isinstance(value, str) or not value.strip():
        return None
    name = value.strip().replace("\\", "/").rsplit("/", 1)[-1].lower()
    name = name.split(".rf.", 1)[0]
    name = re.sub(r"\.(?:jpg|jpeg|png|bmp|webp)$", "", name)
    return re.sub(r"_(?:jpg|jpeg|png)$", "", name) or None


def valid_hash(value):
    return value.lower() if isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) else None


def audit_overlap(base_rows, intake_rows):
    indices = {kind: defaultdict(list) for kind in ("bytes", "pixels", "name")}
    for row in base_rows:
        for kind, value in (("bytes", row.get("file_sha256") or row.get("sha256")),
                            ("pixels", row.get("pixel_sha256"))):
            key = valid_hash(value)
            if key:
                indices[kind][key].append(row)
        provenance = row.get("provenance")
        names = (row.get("id"), row.get("image"), row.get("source_image"),
                 provenance.get("source_filename") if isinstance(provenance, dict) else None)
        for name in {canonical_source_name(name) for name in names} - {None}:
            indices["name"][name].append(row)
    output = []
    for row in intake_rows:
        canonical = canonical_source_name(row.get("source_filename"))
        keys = {"bytes": valid_hash(row.get("file_sha256")),
                "pixels": valid_hash(row.get("pixel_sha256")), "name": canonical}
        matches = {}
        for kind, key in keys.items():
            for match in indices[kind].get(key, ()) if key is not None else ():
                entry = matches.setdefault(match["id"], {"id": match["id"], "split": match.get("split"), "evidence": []})
                if kind not in entry["evidence"]:
                    entry["evidence"].append(kind)
        duplicate_bytes = any("bytes" in entry["evidence"] for entry in matches.values())
        duplicate_pixels = any("pixels" in entry["evidence"] for entry in matches.values())
        prior = row.get("triage_reason")
        if duplicate_bytes:
            decision = "exact-byte-existing"
        elif duplicate_pixels:
            decision = "exact-rgb-existing"
        elif prior and prior != PENDING:
            decision = "retain-prior-triage-exclusion"
        else:
            decision = "pending-semantic-scene-review"
        # Separate numeric filename namespaces often reuse IDs for different photos.
        audit = {"canonicalSourceName": canonical, "matches": sorted(matches.values(), key=lambda entry: entry["id"]),
                 "contentDuplicate": duplicate_bytes or duplicate_pixels,
                 "filenameCollisionAdvisory": any("name" in entry["evidence"] for entry in matches.values()),
                 "filenameProvesDuplicate": False, "decision": decision}
        output.append(dict(deepcopy(row), source_overlap_audit=audit, accepted=False, imported=False, project_split=None))
    return output


def read_rows(path):
    raw = path.read_bytes()
    rows = json.loads(raw.decode("utf-8-sig"))
    if not isinstance(rows, list):
        raise ValueError("Input must be a JSON array")
    seen = set()
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"].strip():
            raise ValueError("Every record needs a nonempty string ID")
        if row["id"] in seen:
            raise ValueError("Duplicate record ID")
        seen.add(row["id"])
    return rows, hashlib.sha256(raw).hexdigest()


def verify_files(rows, root, *, intake):
    verified = []
    for index, original in enumerate(rows):
        row = dict(original)
        image = Path(row["image"])
        image = image if image.is_absolute() else root / image
        file_sha, pixel_sha, width, height = compute_hashes(image.read_bytes())
        expected = row.get("file_sha256") if intake else row.get("sha256") or row.get("file_sha256")
        if valid_hash(expected) != file_sha:
            raise ValueError(f"Image hash mismatch: {row['id']}")
        if row.get("pixel_sha256") and valid_hash(row["pixel_sha256"]) != pixel_sha:
            raise ValueError(f"Canonical RGB hash mismatch: {row['id']}")
        if (row.get("width"), row.get("height")) != (width, height):
            raise ValueError(f"Image dimensions mismatch: {row['id']}")
        # rgb_hash uses another convention in the base dataset; recompute instead.
        row.update(file_sha256=file_sha, pixel_sha256=pixel_sha)
        if intake:
            label = Path(row["label"])
            label = label if label.is_absolute() else root / label
            label_sha = hashlib.sha256(label.read_bytes()).hexdigest()
            if valid_hash(row.get("label_sha256")) != label_sha:
                raise ValueError(f"Label hash mismatch: {row['id']}")
        verified.append(row)
        if (index + 1) % 1000 == 0:
            print(json.dumps({"phase": "verify-intake" if intake else "verify-base", "checked": index + 1}), flush=True)
    return verified


def run(base_manifest, intake, output):
    base_manifest, intake, output = base_manifest.resolve(), intake.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError("Output already exists; original audits are immutable")
    for source in (base_manifest, intake):
        if output == source or output in source.parents or source.parent in output.parents:
            raise ValueError("Output must be outside input directories")
    base_rows, base_sha = read_rows(base_manifest)
    intake_rows, intake_sha = read_rows(intake)
    base_rows = verify_files(base_rows, base_manifest.parent, intake=False)
    intake_rows = verify_files(intake_rows, intake.parent, intake=True)
    rows = audit_overlap(base_rows, intake_rows)
    if hashlib.sha256(base_manifest.read_bytes()).hexdigest() != base_sha or hashlib.sha256(intake.read_bytes()).hexdigest() != intake_sha:
        raise RuntimeError("An input manifest changed during the audit")
    summary = {"status": "NOT_READY_FOR_TRAINING", "accepted": False, "imported": False,
               "baseManifestSha256": base_sha, "intakeSha256": intake_sha,
               "baseImageBytesAndCanonicalRgbVerified": len(base_rows),
               "intakeImageAndLabelBytesVerified": len(intake_rows),
               "canonicalPixelHashMethod": "sha256(width + 'x' + height + '_RGB:' + RGB_bytes)",
               "decisionCounts": dict(Counter(row["source_overlap_audit"]["decision"] for row in rows)),
               "filenameCollisionAdvisories": sum(row["source_overlap_audit"]["filenameCollisionAdvisory"] for row in rows),
               "contentDuplicates": sum(row["source_overlap_audit"]["contentDuplicate"] for row in rows),
               "limits": ["Filename collisions alone never prove image or scene identity.",
                          "Perceptual and scene/video overlap still require review; byte/RGB inequality does not prove independence.",
                          "No annotations were accepted or images imported; frozen datasets are unchanged."]}
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("audit.json", rows), ("summary.json", summary)):
        (output / name).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-manifest", type=Path, required=True)
    parser.add_argument("--intake", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.base_manifest, args.intake, args.output), indent=2))


if __name__ == "__main__":
    main()
