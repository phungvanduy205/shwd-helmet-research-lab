"""Shel5k reflection crop detection and bounding box transformation."""

import numpy as np


def propose_reflection_crop(rgb):
    """Detect paired reflected borders on rows or columns."""
    if not isinstance(rgb, np.ndarray):
        raise ValueError("rgb must be a numpy ndarray")
    if not np.issubdtype(rgb.dtype, np.number):
        raise ValueError("rgb must be numeric")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must have shape (H, W, 3)")
    if rgb.shape[0] <= 0 or rgb.shape[1] <= 0 or rgb.size == 0:
        raise ValueError("rgb must be non-empty")
    if not np.all(np.isfinite(rgb)):
        raise ValueError("rgb must contain only finite numbers")

    h, w = rgb.shape[:2]
    if float(np.std(rgb)) < 12.0:
        return {
            "crop_xyxy": [0, 0, int(w), int(h)],
            "detected": False,
            "evidence": {
                "axis": None,
                "seam_errors": None,
                "reason": "low_std",
            },
        }

    def calc_seam_error(arr, t, k):
        length = arr.shape[0]
        if t - k < 0 or t + k > length:
            return None
        left = arr[t - k:t][::-1].astype(float)
        right_sym = arr[t:t + k].astype(float)
        err_sym = float(np.mean(np.abs(left - right_sym)))

        if t + 1 + k <= length:
            right_ref = arr[t + 1:t + 1 + k].astype(float)
            err_ref = float(np.mean(np.abs(left - right_ref)))
            return min(err_sym, err_ref)
        elif k > 8 and t + k <= length:
            k_ref = k - 1
            left_ref = arr[t - k_ref:t][::-1].astype(float)
            right_ref = arr[t + 1:t + 1 + k_ref].astype(float)
            err_ref = float(np.mean(np.abs(left_ref - right_ref)))
            return min(err_sym, err_ref)
        return err_sym

    def find_reflection_axis(arr):
        arr = arr.astype(np.float32, copy=False)
        error_cache = {}

        def seam_error(t, k):
            key = (t, k)
            if key not in error_cache:
                error_cache[key] = calc_seam_error(arr, t, k)
            return error_cache[key]

        length = arr.shape[0]
        max_a = int(np.floor(0.27 * length))
        if max_a < 8:
            return None

        best_cand = None
        best_mean_err = float("inf")

        for a in range(8, max_a + 1):
            for d in range(-3, 4):
                b = length - a + d
                if (b - a) < 0.45 * length:
                    continue
                if a < 8 or (length - b) < 8:
                    continue

                k = min(12, a, length - b)
                if k < 8:
                    continue

                err_a = seam_error(a, k)
                if err_a is None or err_a > 6.0:
                    continue

                err_b = seam_error(b, k)
                if err_b is None or err_b > 6.0:
                    continue

                mean_err = (err_a + err_b) / 2.0
                if mean_err > 4.5:
                    continue

                neighbor_offsets = list(range(-20, -7)) + list(range(8, 21))

                neighbor_errs_a = []
                for off in neighbor_offsets:
                    t_adj = a + off
                    n_err = seam_error(t_adj, k)
                    if n_err is not None:
                        neighbor_errs_a.append(n_err)
                if not neighbor_errs_a:
                    continue
                med_a = float(np.median(neighbor_errs_a))
                if med_a <= (err_a * 2.0 + 2.0):
                    continue

                neighbor_errs_b = []
                for off in neighbor_offsets:
                    t_adj = b + off
                    n_err = seam_error(t_adj, k)
                    if n_err is not None:
                        neighbor_errs_b.append(n_err)
                if not neighbor_errs_b:
                    continue
                med_b = float(np.median(neighbor_errs_b))
                if med_b <= (err_b * 2.0 + 2.0):
                    continue

                if mean_err < best_mean_err:
                    best_mean_err = mean_err
                    best_cand = {
                        "a": a,
                        "b": b,
                        "err_a": err_a,
                        "err_b": err_b,
                        "mean_err": mean_err,
                    }
        return best_cand

    row_cand = find_reflection_axis(rgb)
    col_arr = np.transpose(rgb, (1, 0, 2))
    col_cand = find_reflection_axis(col_arr)

    if row_cand is not None and col_cand is not None:
        return {
            "crop_xyxy": [0, 0, int(w), int(h)],
            "detected": False,
            "evidence": {
                "axis": "ambiguous",
                "seam_errors": {
                    "rows": [float(row_cand["err_a"]), float(row_cand["err_b"])],
                    "columns": [float(col_cand["err_a"]), float(col_cand["err_b"])],
                },
                "reason": "both_axes_passed",
            },
        }

    if row_cand is not None:
        return {
            "crop_xyxy": [0, int(row_cand["a"]), int(w), int(row_cand["b"])],
            "detected": True,
            "evidence": {
                "axis": "rows",
                "seam_errors": [float(row_cand["err_a"]), float(row_cand["err_b"])],
                "reason": "rows_reflection_detected",
            },
        }

    if col_cand is not None:
        return {
            "crop_xyxy": [int(col_cand["a"]), 0, int(col_cand["b"]), int(h)],
            "detected": True,
            "evidence": {
                "axis": "columns",
                "seam_errors": [float(col_cand["err_a"]), float(col_cand["err_b"])],
                "reason": "columns_reflection_detected",
            },
        }

    return {
        "crop_xyxy": [0, 0, int(w), int(h)],
        "detected": False,
        "evidence": {
            "axis": None,
            "seam_errors": None,
            "reason": "no_reflection_detected",
        },
    }


def transform_head_boxes(boxes, width, height, crop_xyxy):
    """Transform bounding boxes according to crop coordinates."""
    if isinstance(width, bool) or not isinstance(width, (int, np.integer)) or width <= 0:
        raise ValueError("width must be a positive integer")
    if isinstance(height, bool) or not isinstance(height, (int, np.integer)) or height <= 0:
        raise ValueError("height must be a positive integer")

    if not isinstance(crop_xyxy, (list, tuple, np.ndarray)) or len(crop_xyxy) != 4:
        raise ValueError("crop_xyxy must contain four coordinates")
    for c in crop_xyxy:
        if isinstance(c, bool) or not isinstance(c, (int, np.integer)):
            raise ValueError("crop_xyxy coordinates must be nonbool integers")

    cx1, cy1, cx2, cy2 = int(crop_xyxy[0]), int(crop_xyxy[1]), int(crop_xyxy[2]), int(crop_xyxy[3])
    if not (0 <= cx1 < cx2 <= width and 0 <= cy1 < cy2 <= height):
        raise ValueError("crop_xyxy must be within image bounds with x1 < x2 and y1 < y2")

    if not isinstance(boxes, list):
        raise ValueError("boxes must be a list")

    crop_w = cx2 - cx1
    crop_h = cy2 - cy1

    retained_boxes = []
    removed_boxes = []
    issues = []

    for box in boxes:
        if not isinstance(box, dict):
            raise ValueError("each box must be a dict")
        if "class_id" not in box:
            raise ValueError("box missing class_id")
        cid = box["class_id"]
        if isinstance(cid, bool) or not isinstance(cid, (int, np.integer)) or cid not in (0, 1):
            raise ValueError("class_id must be nonbool int 0 or 1")

        if "source_xyxy" not in box:
            raise ValueError("box missing source_xyxy")
        s = box["source_xyxy"]
        if not isinstance(s, (list, tuple, np.ndarray)) or len(s) != 4:
            raise ValueError("source_xyxy must contain four coordinates")
        for v in s:
            if isinstance(v, bool) or not isinstance(v, (int, float, np.number)) or not np.isfinite(v):
                raise ValueError("source_xyxy coordinates must be finite numeric")

        sx1, sy1, sx2, sy2 = float(s[0]), float(s[1]), float(s[2]), float(s[3])
        if sx1 < 0 or sy1 < 0 or sx2 > width or sy2 > height or sx1 >= sx2 or sy1 >= sy2:
            raise ValueError("source_xyxy must be within source bounds and have positive area")

        if "bbox" not in box:
            raise ValueError("box missing bbox")
        b = box["bbox"]
        if not isinstance(b, (list, tuple, np.ndarray)) or len(b) != 4:
            raise ValueError("bbox must contain four coordinates")
        for v in b:
            if isinstance(v, bool) or not isinstance(v, (int, float, np.number)) or not np.isfinite(v):
                raise ValueError("bbox coordinates must be finite numeric")

        b_arr = np.array([float(x) for x in b], dtype=float)
        if np.any(b_arr < -1e-6) or np.any(b_arr > 1.0 + 1e-6):
            raise ValueError("bbox must be normalized in [0, 1]")

        exp_cxcywh = np.array(
            [(sx1 + sx2) / (2.0 * width), (sy1 + sy2) / (2.0 * height), (sx2 - sx1) / width, (sy2 - sy1) / height],
            dtype=float,
        )
        if np.max(np.abs(b_arr - exp_cxcywh)) > 1e-6:
            raise ValueError("bbox is not consistent with source_xyxy within 1e-6")

        if sx2 <= cx1 or sx1 >= cx2 or sy2 <= cy1 or sy1 >= cy2:
            removed_boxes.append(box)
            continue

        ix1 = max(sx1, float(cx1))
        iy1 = max(sy1, float(cy1))
        ix2 = min(sx2, float(cx2))
        iy2 = min(sy2, float(cy2))

        if ix2 <= ix1 or iy2 <= iy1:
            removed_boxes.append(box)
            continue

        orig_area = (sx2 - sx1) * (sy2 - sy1)
        retained_area = (ix2 - ix1) * (iy2 - iy1)
        if orig_area > 0 and (retained_area / orig_area) < 0.8:
            issues.append("ambiguous_boundary_box")

        tx1 = ix1 - float(cx1)
        ty1 = iy1 - float(cy1)
        tx2 = ix2 - float(cx1)
        ty2 = iy2 - float(cy1)

        new_bbox = [
            float((tx1 + tx2) / (2.0 * crop_w)),
            float((ty1 + ty2) / (2.0 * crop_h)),
            float((tx2 - tx1) / crop_w),
            float((ty2 - ty1) / crop_h),
        ]

        retained_box = dict(box)
        retained_box["class_id"] = box["class_id"]
        retained_box["original_source_xyxy"] = list(box["source_xyxy"])
        retained_box["source_xyxy"] = [tx1, ty1, tx2, ty2]
        retained_box["bbox"] = new_bbox
        retained_boxes.append(retained_box)

    return {
        "boxes": retained_boxes,
        "removed": removed_boxes,
        "issues": issues,
        "accepted": False,
        "visual_review_passed": False,
        "annotation_review_passed": False,
    }
