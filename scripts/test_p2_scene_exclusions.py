"""Ensure HTTP-exposed scenes cannot re-enter a future data intake."""
import json
from pathlib import Path
import unittest

from scripts.append_reviewed_supplement import (
    compute_decoded_rgb_hashes, load_development_exclusions,
    reject_development_overlap,
)


ROOT = Path(__file__).resolve().parents[1]


class ExposedSceneExclusionTests(unittest.TestCase):
    def test_exposed_scenes_are_blocked_by_each_identity_signal(self):
        annotations = json.loads((ROOT / "docs/model-quality/p2-extra-scenes-20261110/reviewed-regions.json").read_text(encoding="utf-8"))
        index, _ = load_development_exclusions(ROOT / "docs/model-quality/development-image-exclusions.json")
        self.assertEqual(len(annotations["cases"]), 4)
        for name, case in annotations["cases"].items():
            image = ROOT / case["image"]
            from PIL import Image
            with Image.open(image) as source:
                width, height = source.size
            legacy, canonical, _, _ = compute_decoded_rgb_hashes(image, width, height)
            probes = [
                ({"id": name}, "0" * 64, "1" * 64, None),
                ({"id": "renamed"}, case["inputSha256"], "1" * 64, None),
                ({"id": "renamed"}, "0" * 64, legacy, canonical),
                ({"id": "renamed", "source_filename_group": case["sourceFilenameGroup"]}, "0" * 64, "1" * 64, None),
            ]
            for record, file_sha, rgb_sha, canonical_sha in probes:
                with self.subTest(scene=name, identity=record, sha=file_sha):
                    with self.assertRaisesRegex(ValueError, "Development-only image rejected"):
                        reject_development_overlap(record, file_sha, rgb_sha, index,
                                                   canonical_pixel_sha=canonical_sha)


if __name__ == "__main__":
    unittest.main()
