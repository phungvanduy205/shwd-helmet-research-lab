import numpy as np
import pytest

from scripts.shel5k_reflection_crop import propose_reflection_crop, transform_head_boxes


@pytest.mark.parametrize('mode', ['symmetric', 'reflect'])
@pytest.mark.parametrize('axis', [0, 1])
def test_recovers_known_reflected_border(mode, axis):
    original = np.random.default_rng(721).integers(0, 256, (120, 120, 3), dtype=np.uint8)
    padding = [(0, 0), (0, 0), (0, 0)]
    padding[axis] = (20, 20)
    padded = np.pad(original, padding, mode=mode)
    result = propose_reflection_crop(padded)
    expected = [0, 20, 120, 140] if axis == 0 else [20, 0, 140, 120]
    assert result['detected']
    assert max(abs(a - b) for a, b in zip(result['crop_xyxy'], expected)) <= 1


def test_uniform_random_and_ambiguous_images_stay_unchanged():
    rng = np.random.default_rng(102)
    random = rng.integers(0, 256, (120, 120, 3), dtype=np.uint8)
    for image in (np.full((120, 120, 3), 80, dtype=np.uint8), random,
                  np.pad(random, ((20, 20), (20, 20), (0, 0)), mode='symmetric')):
        result = propose_reflection_crop(image)
        h, w = image.shape[:2]
        assert not result['detected']
        assert result['crop_xyxy'] == [0, 0, w, h]


def box(coords, cls=0):
    x1, y1, x2, y2 = coords
    return {'class_id': cls, 'source_xyxy': coords,
            'bbox': [(x1 + x2) / 200, (y1 + y2) / 200,
                     (x2 - x1) / 100, (y2 - y1) / 100]}


def test_crop_transforms_labels_without_class_changes_or_acceptance():
    inputs = [box([20, 30, 40, 50]), box([20, 10, 40, 30], 1), box([60, 0, 80, 15])]
    result = transform_head_boxes(inputs, 100, 100, [0, 20, 100, 80])
    assert len(result['boxes']) == 2
    assert len(result['removed']) == 1
    assert result['boxes'][0]['source_xyxy'] == [20, 10, 40, 30]
    assert result['boxes'][0]['bbox'] == pytest.approx([.3, 1 / 3, .2, 1 / 3])
    assert result['boxes'][1]['class_id'] == 1
    assert result['boxes'][1]['source_xyxy'] == [20, 0, 40, 10]
    assert result['issues']
    assert inputs[0]['source_xyxy'] == [20, 30, 40, 50]
    for name in ('accepted', 'visual_review_passed', 'annotation_review_passed'):
        assert result[name] is False


@pytest.mark.parametrize('bad', [box([20, 10, 40, 30], True), box([20, 10, 40, float('nan')]),
                                box([40, 10, 20, 30]), box([-1, 10, 20, 30])])
def test_invalid_label_geometry_is_rejected(bad):
    with pytest.raises(ValueError):
        transform_head_boxes([bad], 100, 100, [0, 20, 100, 80])


def test_invalid_crop_and_image_rejected():
    for crop in ([0, 20, 101, 80], [0, True, 100, 80], [0, 80, 100, 20]):
        with pytest.raises(ValueError):
            transform_head_boxes([box([20, 30, 40, 50])], 100, 100, crop)
    for image in (np.zeros((0, 3, 3)), np.zeros((10, 10)), np.full((10, 10, 3), np.nan)):
        with pytest.raises(ValueError):
            propose_reflection_crop(image)
