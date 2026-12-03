"""Screen proposed image pairs for geometric overlap; never accept dataset rows."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import cv2
import numpy as np

PARAMETERS = {
    'normalizedSize': 640, 'siftFeatures': 1500, 'loweRatio': .75,
    'ransacReprojectionPixels': 3., 'seed': 42,
    'minimumInliers': 12, 'minimumInlierFraction': .5, 'minimumCoverageEach': .08,
}


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_image(path: Path):
    raw = path.read_bytes()
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None or not image.size:
        raise ValueError(f'Unreadable image: {path}')
    height, width = image.shape
    normalized = cv2.resize(image, (640, 640), interpolation=cv2.INTER_AREA)
    return normalized, {'path': str(path), 'sha256': digest(raw), 'width': width, 'height': height}


def coverage(points) -> float:
    if len(points) < 3:
        return 0.
    hull = cv2.convexHull(np.asarray(points, dtype=np.float32).reshape(-1, 2))
    return float(cv2.contourArea(hull) / (640 * 640))


def analyze_pair(left_path: Path, right_path: Path) -> dict:
    left_path, right_path = Path(left_path).resolve(), Path(right_path).resolve()
    left, left_meta = read_image(left_path)
    right, right_meta = read_image(right_path)
    sift = cv2.SIFT_create(nfeatures=PARAMETERS['siftFeatures'])
    left_keys, left_desc = sift.detectAndCompute(left, None)
    right_keys, right_desc = sift.detectAndCompute(right, None)
    result = {
        'left': left_meta, 'right': right_meta, 'parameters': dict(PARAMETERS),
        'keypointsLeft': len(left_keys), 'keypointsRight': len(right_keys),
        'ratioPassMatches': 0, 'uniqueCorrespondences': 0,
        'inliers': 0, 'inlierFraction': None,
        'coverageLeft': None, 'coverageRight': None, 'homography': None,
        'advisory_review_required': False, 'status': 'INCONCLUSIVE',
        'reason': 'Insufficient distinct feature correspondences',
        'accepted': False, 'imported': False, 'sceneIndependenceVerified': False,
    }
    if left_desc is not None and right_desc is not None and len(right_desc) >= 2:
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(left_desc, right_desc, k=2)
        passing = [pair[0] for pair in pairs if len(pair) == 2
                   and pair[0].distance < PARAMETERS['loweRatio'] * pair[1].distance]
        result['ratioPassMatches'] = len(passing)
        # Repeated destinations must not inflate geometric evidence.
        matches, used_train = [], set()
        for match in sorted(passing, key=lambda m: (m.distance, m.queryIdx, m.trainIdx)):
            if match.trainIdx not in used_train:
                used_train.add(match.trainIdx)
                matches.append(match)
        result['uniqueCorrespondences'] = len(matches)
        if len(matches) >= 4:
            src = np.float32([left_keys[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
            dst = np.float32([right_keys[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
            cv2.setRNGSeed(PARAMETERS['seed'])
            matrix, mask = cv2.findHomography(
                src, dst, cv2.RANSAC, PARAMETERS['ransacReprojectionPixels'],
            )
            if matrix is not None and mask is not None and np.isfinite(matrix).all():
                selected = mask.reshape(-1).astype(bool)
                count = int(selected.sum())
                fraction = count / len(matches)
                left_coverage, right_coverage = coverage(src[selected]), coverage(dst[selected])
                result.update(inliers=count, inlierFraction=fraction,
                              coverageLeft=left_coverage, coverageRight=right_coverage,
                              homography=matrix.tolist())
                flagged = (count >= PARAMETERS['minimumInliers']
                           and fraction >= PARAMETERS['minimumInlierFraction']
                           and min(left_coverage, right_coverage) >= PARAMETERS['minimumCoverageEach'])
                result.update(advisory_review_required=flagged,
                              status='GEOMETRIC_OVERLAP_REVIEW_REQUIRED' if flagged else 'INCONCLUSIVE',
                              reason='Spatially distributed geometric correspondences; inspect originals'
                              if flagged else 'Advisory threshold not met; scene independence remains unknown')
    for path, metadata in ((left_path, left_meta), (right_path, right_meta)):
        if digest(path.read_bytes()) != metadata['sha256']:
            raise RuntimeError(f'Source changed during comparison: {path}')
    return result


def run(pairs_path: Path, output: Path) -> dict:
    pairs_path, output = Path(pairs_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    original = pairs_path.read_bytes()
    rows = json.loads(original.decode('utf-8-sig'))
    if not isinstance(rows, list) or not rows:
        raise ValueError('Pairs must be a nonempty JSON array')
    ids, validated = set(), []
    source_paths = {pairs_path}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Every pair must be an object')
        rid = row.get('id')
        if (not isinstance(rid, str) or not re.fullmatch(r'[A-Za-z0-9_-]+', rid)
                or rid in ids):
            raise ValueError('Pair IDs must be unique safe ASCII filename tokens')
        ids.add(rid)
        paths = []
        for key in ('left', 'right'):
            if not isinstance(row.get(key), str) or not row[key].strip():
                raise ValueError(f'Missing image path: {key}')
            path = Path(row[key])
            path = (path if path.is_absolute() else pairs_path.parent / path).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            paths.append(path)
            source_paths.add(path)
        validated.append((rid, *paths))
    if any(output == path or output in path.parents or path in output.parents for path in source_paths):
        raise ValueError('Output overlaps an input path')
    expected = {path: digest(path.read_bytes()) for path in source_paths}
    records = []
    for rid, left, right in validated:
        records.append(dict(id=rid, **analyze_pair(left, right)))
        if len(records) % 10 == 0:
            print(json.dumps({'compared': len(records), 'total': len(validated)}), flush=True)
    if any(digest(path.read_bytes()) != value for path, value in expected.items()):
        raise RuntimeError('An input changed during the audit')
    report = {
        'status': 'SCREEN_ONLY_NOT_ACCEPTED', 'pairInputSha256': digest(original),
        'parameters': dict(PARAMETERS), 'records': records,
        'limits': ['Feature matches can come from shared backgrounds or overlays; visual confirmation is required.',
                   'Unflagged and low-texture pairs remain inconclusive, not certified different scenes.',
                   'This pair screen is not an exhaustive image-retrieval or source/video independence audit.',
                   'No original images, labels, dataset splits or serving models were modified.'],
    }
    encoded = json.dumps(report, indent=2, allow_nan=False)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'report.json').write_text(encoded + '\n', encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    report = run(args.pairs, args.output)
    print(json.dumps({'pairs': len(report['records']), 'advisories': sum(
        r['advisory_review_required'] for r in report['records']), 'status': report['status']}))


if __name__ == '__main__':
    main()
