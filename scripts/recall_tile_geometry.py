"""Train tile geometry; reject boundary fragments rather than create false negatives."""
from math import isfinite


def tile_windows(width, height, size=640, overlap=0.20):
    if width <= 0 or height <= 0 or size <= 0 or not 0 <= overlap < 1:
        raise ValueError("Invalid image/tile dimensions or overlap")
    stride = max(1, round(size * (1 - overlap)))

    def starts(length):
        end = max(0, length - size)
        return sorted(set([*range(0, end + 1, stride), end]))

    return [(x, y, min(x + size, width), min(y + size, height))
            for y in starts(height) for x in starts(width)]


def transform_labels(labels, width, height, window, context=4):
    """Return YOLO labels, or None if any visible head loses required context.

    No visible fragment is silently dropped from an otherwise retained tile.
    Image-edge context is allowed to be absent only at the original image edge.
    Coordinates use the exact integer pixel window used to crop the image.
    """
    left, top, right, bottom = window
    if not (0 <= left < right <= width and 0 <= top < bottom <= height) or context < 0:
        raise ValueError("Invalid crop window/context")
    result = []
    for cls, x, y, w, h in labels:
        if cls not in (0, 1) or not all(isfinite(v) for v in (x, y, w, h)):
            raise ValueError("Invalid class or nonfinite label")
        if w <= 0 or h <= 0:
            raise ValueError("Nonpositive box")
        x1, y1 = (x - w / 2) * width, (y - h / 2) * height
        x2, y2 = (x + w / 2) * width, (y + h / 2) * height
        epsilon = 1e-5
        if x1 < -epsilon or y1 < -epsilon or x2 > width + epsilon or y2 > height + epsilon:
            raise ValueError("Box outside parent image")
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(width, x2), min(height, y2)
        if min(x2, right) <= max(x1, left) or min(y2, bottom) <= max(y1, top):
            continue
        if (x1 < left or y1 < top or x2 > right or y2 > bottom
                or (left > 0 and x1 - left < context)
                or (top > 0 and y1 - top < context)
                or (right < width and right - x2 < context)
                or (bottom < height and bottom - y2 < context)):
            return None
        result.append((cls, ((x1 + x2) / 2 - left) / (right - left),
                       ((y1 + y2) / 2 - top) / (bottom - top),
                       (x2 - x1) / (right - left), (y2 - y1) / (bottom - top)))
    return result
