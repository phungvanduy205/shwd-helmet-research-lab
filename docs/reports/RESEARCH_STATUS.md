# Research status

This repository contains the application, training/evaluation tooling and
selected result reports. Large datasets, Python environments, model weights,
camera error captures and local worker logs are stored outside Git.

## Dataset versions

| Dataset | Train | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| SHWD v1 historical anchor | 4823 | 1205 | 1514 | 7542 |
| SHWD construction occlusion v3 | 5125 | 1205 | 1514 | 7844 |

The v3 increase is 75 real training images and 227 synthetic training images.
Its standard validation/test splits have not been expanded with subtype-reviewed
headwear examples. The separately evaluated regression set is reused and cannot
be represented as a new independent test.

## Current results and limitations

The selected hard-example report records actual completed 20-epoch supplemental
runs of YOLOv8n and YOLO11n. These runs did not establish resolution of arbitrary
head-cover false positives, and their checkpoints were not automatically activated.
The historical YOLO11 baseline completed 100/100 epochs on October 21, 2026,
with the original 70 history rows preserved. Its frozen best checkpoint was
evaluated on validation and test; measured results and target status are in
`evaluation-targets-20261021.md`, `.csv`, `.json` and `.docx`. The dashboard shows
epoch deltas and explicit before/after comparisons. This does not establish that
the head-covering errors are resolved or that all acceptance targets are met.

The positive target is a construction safety hardhat worn on a human head.
Ordinary caps, knit hats, motorcycle/bicycle helmets, cloth, books, boxes and
detached hardhats must not count as compliant worn hardhats. Unknown or obscured
cases must not be represented as verified compliance.

## New data preparation

Construction-PPE has been downloaded for review. Inspection found repeated
scenes and non-construction images, so the full archive is not accepted for
training merely because it has compatible class names.
SHEL5K and SH17 are being assessed against label semantics, licensing,
cross-dataset duplicates and source-group separation.

No 97-98 percent performance or superiority over published work is established.
Published numbers with different classes, splits and evaluation protocols are
reference context, not direct evidence of a better model.

## Working through GitHub

Use a branch for each change, run the Python checks and frontend build, and
review the diff before merging. GitHub Actions checks code; GPU training remains
a separate local process with its own checkpoints and measured result reports.
Do not upload credentials, raw camera captures, large model binaries or datasets.
Preserve dataset licenses and publish exact versions/hashes and split manifests
when a new data preparation stage is accepted.
