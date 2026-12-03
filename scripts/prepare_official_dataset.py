"""Generate split-first catalog files for a copied frozen dataset; never edit the source."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def prepare(dataset: Path, source: Path) -> None:
    dataset, source = dataset.resolve(), source.resolve()
    if dataset == source or source in dataset.parents or dataset in source.parents:
        raise ValueError("source and destination must be separate directories")
    if (dataset / "Provenance").exists():
        raise ValueError("already prepared; refusing to overwrite")
    source_manifest_bytes = (source / "manifest.json").read_bytes()
    if (dataset / "manifest.json").read_bytes() != source_manifest_bytes:
        raise ValueError("destination must start with an unchanged copied source manifest")
    rows = copy.deepcopy(json.loads(source_manifest_bytes))
    for row in rows:
        split = row["split"].title()
        row["image"] = f"{split}/images/{Path(row['image']).name}"
        row["label"] = f"{split}/labels/{Path(row['label']).name}"
        for key in ("image", "label"):
            path = dataset / row[key]
            if not path.is_file():
                raise ValueError(f"copied file missing: {path}")
            expected = row["sha256" if key == "image" else "label_sha256"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f"copied file hash mismatch: {path}")
    provenance = dataset / "Provenance"
    provenance.mkdir()
    for name in ("manifest.json", "metadata.json", "summary.json", "statistics.json", "audit.json", "reports", "data.yaml"):
        path = dataset / name
        if path.exists():
            path.rename(provenance / name)
    manifest_text = json.dumps(rows, ensure_ascii=False, indent=2) + "\n"
    (dataset / "manifest.json").write_bytes(manifest_text.encode("utf-8"))
    metadata = json.loads((source / "metadata.json").read_text(encoding="utf-8"))
    metadata.update({
        "source": "SHWD_10K",
        "layout": "Train|Val|Test / images|labels",
        "manifestSha": hashlib.sha256(manifest_text.encode("utf-8")).hexdigest(),
        "sourceManifestSha": hashlib.sha256(source_manifest_bytes).hexdigest(),
        "annotationReview": "inherited; not newly visually certified",
    })
    (dataset / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Omitting path lets the installed loader resolve from this YAML's directory.
    (dataset / "data.yaml").write_text(
        "train: Train/images\nval: Val/images\ntest: Test/images\nnc: 2\nnames:\n  0: hat\n  1: person\n",
        encoding="utf-8",
    )
    print(f"Prepared {dataset}: {len(rows)} records; source unchanged", flush=True)


if __name__ == "__main__":
    prepare(ROOT / "datasets/Official/SHWD_10K", ROOT / "datasets/shwd_reviewed_v11")
