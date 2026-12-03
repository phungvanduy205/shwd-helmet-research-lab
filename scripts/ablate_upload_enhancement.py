"""Create controlled upload-enhancement ablation manifests.

The generated images are development evidence only. They must not be added to
Train/Val/Test or used to claim a global metric improvement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps, ImageStat


ROOT = Path(__file__).resolve().parents[1]
MODEL_QUALITY = ROOT / "docs" / "model-quality"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def enhance_for_ablation(image: Image.Image) -> tuple[Image.Image, dict[str, float | bool]]:
    """Apply bounded photometric correction without resizing or inventing detail."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    stat = ImageStat.Stat(rgb.convert("L"))
    mean = float(stat.mean[0])
    stddev = float(stat.stddev[0])

    # Only correct images that are measurably flat or very dark. This avoids
    # changing well-exposed uploads where sharpening can create false edges.
    needs_contrast = stddev < 42.0
    needs_brightness = mean < 48.0
    corrected = rgb
    if needs_contrast or needs_brightness:
        corrected = ImageOps.autocontrast(corrected, cutoff=1)
        if needs_brightness and mean < 40.0:
            corrected = ImageEnhance.Brightness(corrected).enhance(1.08)
    # A small unsharp pass is intentionally conservative and never changes size.
    corrected = ImageEnhance.Sharpness(corrected).enhance(1.12)
    return corrected, {
        "meanLuma": round(mean, 4),
        "lumaStddev": round(stddev, 4),
        "contrastApplied": bool(needs_contrast or needs_brightness),
        "brightnessApplied": bool(needs_brightness and mean < 40.0),
        "sharpnessFactor": 1.12,
    }


def adaptive_enhancement(image: Image.Image) -> tuple[Image.Image, dict[str, float | bool]]:
    """Correct only measured low-light/flat images; leave normal images untouched."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    stat = ImageStat.Stat(rgb.convert("L"))
    mean = float(stat.mean[0])
    stddev = float(stat.stddev[0])
    needs_contrast = stddev < 42.0
    needs_brightness = mean < 48.0
    corrected = rgb
    if needs_contrast or needs_brightness:
        corrected = ImageOps.autocontrast(corrected, cutoff=1)
        if needs_brightness and mean < 40.0:
            corrected = ImageEnhance.Brightness(corrected).enhance(1.08)
    return corrected, {
        "meanLuma": round(mean, 4),
        "lumaStddev": round(stddev, 4),
        "contrastApplied": bool(needs_contrast or needs_brightness),
        "brightnessApplied": bool(needs_brightness and mean < 40.0),
        "sharpnessFactor": 1.0,
    }


def build_variant(manifest_path: Path, output_root: Path, variant: str) -> Path:
    source = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = source.get("cases")
    if not isinstance(cases, dict) or not cases:
        raise ValueError("Manifest must contain a non-empty cases object")

    image_root = output_root / "images"
    image_root.mkdir(parents=True, exist_ok=False)
    new_cases: dict[str, dict] = {}
    metadata: dict[str, dict] = {}

    for case_name, case in cases.items():
        raw_path = Path(case["image"])
        source_path = raw_path if raw_path.is_absolute() else ROOT / raw_path
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        with Image.open(source_path) as opened:
            if variant == "original":
                transformed = ImageOps.exif_transpose(opened).convert("RGB")
                info = {"unchanged": True}
            elif variant == "enhanced":
                transformed, info = enhance_for_ablation(opened)
            elif variant == "adaptive":
                transformed, info = adaptive_enhancement(opened)
            else:
                raise ValueError(f"Unknown variant: {variant}")

        # JPEG keeps the ablation inside the service's 5 MB upload contract;
        # PNG can inflate large photographs without improving detector input.
        out_name = f"{case_name}.jpg"
        out_path = image_root / out_name
        transformed.save(out_path, format="JPEG", quality=92, optimize=True, subsampling=0)
        rel = out_path.relative_to(ROOT).as_posix()
        updated = dict(case)
        updated["image"] = rel
        updated["inputSha256"] = sha256(out_path)
        updated["sourceImage"] = str(source_path.relative_to(ROOT).as_posix())
        updated["sourceImageSha256"] = sha256(source_path)
        updated["ablationVariant"] = variant
        new_cases[case_name] = updated
        metadata[case_name] = info

    output = dict(source)
    output["scope"] = f"Upload enhancement ablation ({variant}); development evidence only"
    output["cases"] = new_cases
    output["ablation"] = {
        "variant": variant,
        "sourceManifest": str(manifest_path.relative_to(ROOT).as_posix()),
        "imagesAreDevelopmentOnly": True,
        "preservesDimensions": True,
        "metadata": metadata,
    }
    manifest_out = output_root / "reviewed-regions.json"
    manifest_out.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest_out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--variant", choices=("original", "enhanced", "adaptive"), required=True)
    args = parser.parse_args()

    manifest = args.manifest.resolve()
    output_root = args.output_root.resolve()
    if not manifest.is_file() or not manifest.is_relative_to(ROOT):
        raise ValueError("Manifest must be an existing file inside the project")
    if output_root.exists():
        raise FileExistsError(f"Output already exists: {output_root}")
    if not output_root.is_relative_to(MODEL_QUALITY):
        raise ValueError("Output must be under docs/model-quality")
    output_root.mkdir(parents=True)
    # Keep CLI output ASCII-safe on Windows consoles using legacy code pages.
    print(build_variant(manifest, output_root, args.variant).relative_to(ROOT).as_posix())


if __name__ == "__main__":
    main()
