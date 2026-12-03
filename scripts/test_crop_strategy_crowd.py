"""Guard crowded heads against large-body crop mislabelling."""
import copy
import unittest

from PIL import Image
from backend.head_cascade import classify_proposals, _suppress_lower_body_artifacts
from backend.head_proposals import extract_head_box
from scripts.test_head_refinement import MockCLIPEncoder, make_preprocess


def detection(box, **classification):
    return {
        "classId": 0, "confidence": .8, "rawConfidence": .8, "rawClassId": 0,
        "box": box, "classification": {"pHardhat": .9, **classification},
    }


class CropStrategyCrowdTests(unittest.TestCase):
    def test_tiny_head_cannot_suppress_separate_head_below_even_with_stale_tag(self):
        for source in ([10, 10, 22, 30], None, [1, 2], [0, 0, float("nan"), 100]):
            with self.subTest(source=source):
                items = [
                    detection([10, 10, 22, 30], cropStrategy="large-upper-body-head-focus", sourceBox=source),
                    detection([10, 35, 22, 50]),
                ]
                self.assertEqual(len(_suppress_lower_body_artifacts(items)), 2)

    def test_large_anchor_still_removes_torso_artifact_but_retains_lateral_head(self):
        anchor = detection([10, 10, 70, 70])
        torso = detection([25, 72, 40, 90])
        lateral = detection([100, 72, 115, 90])
        items = [anchor, torso, lateral]
        before = copy.deepcopy(items)
        result = _suppress_lower_body_artifacts(items)
        self.assertEqual([item["box"] for item in result], [anchor["box"], lateral["box"]])
        self.assertEqual(items, before)

    def test_projected_large_source_remains_an_anchor(self):
        anchor = detection(
            [10, 10, 40, 40], cropStrategy="large-upper-body-head-focus",
            sourceBox=[0, 0, 100, 150],
        )
        artifact = detection([15, 42, 30, 57])
        self.assertEqual(len(_suppress_lower_body_artifacts([anchor, artifact])), 1)

    def test_crop_tags_preserve_confidence_geometry_and_input_in_both_paths(self):
        params = {
            "coefficients": [1.] + [0.] * 511, "threshold": .5,
            "crop_large_upper_body": True, "project_focused_box": True,
        }
        for contexts in (None, [0., .12]):
            for box, expected in (
                ([10., 10., 22., 30.], "head-aspect-focus"),
                ([20., 20., 220., 320.], "large-upper-body-head-focus"),
            ):
                with self.subTest(contexts=contexts, box=box):
                    prop = detection(box)
                    before = copy.deepcopy(prop)
                    result = classify_proposals(
                        Image.new("RGB", (400, 400)), [prop], MockCLIPEncoder(),
                        make_preprocess({}), params, context_expansions=contexts,
                    )
                    self.assertEqual(len(result), 1)
                    output = result[0]
                    info = output["classification"]
                    self.assertEqual(info["cropStrategy"], expected)
                    self.assertEqual(info["sourceBox"], box)
                    self.assertEqual(output["rawConfidence"], .8)
                    self.assertEqual(output["confidence"], .8)
                    self.assertEqual(prop, before)
                    if expected == "head-aspect-focus":
                        self.assertEqual(output["box"], extract_head_box(box))
                    else:
                        self.assertNotEqual(output["box"], extract_head_box(box))


if __name__ == "__main__":
    unittest.main()

