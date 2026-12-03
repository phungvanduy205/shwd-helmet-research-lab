# Local workspace cleanup - 2026-11-19

## Scope and outcome

The user explicitly requested permanent deletion of the obsolete experiment and
source-data folders after their runtime dependencies were inspected.

Deleted:

- `Archive/2026-11-12/Datasets/Legacy/Experiments`
- `Archive/2026-11-12/Datasets/Legacy/Sources`
- 28 dataset junctions pointing at those two folders. Other junctions were kept.

No backup of these deleted folders was created. The exact historical experiment
datasets and downloaded source pools cannot be recovered from this cleanup.
Retained reports describe prior results; they do not mean the deleted datasets
remain available to rerun historical experiments. Historical preparation scripts
and saved run arguments referencing deleted dataset aliases will require the
data to be reconstructed before they can be used again.

Drive D free space increased from 1,890,455,552 to 20,729,020,416 bytes
(approximately 18.84 GB reclaimed and 20.73 GB free, decimal units). This is a
drive-level snapshot, not an exclusive per-folder allocation measurement; other
processes may also change free space.

## Preserved and checked

- Official dataset: `datasets/Official/SHWD_10K`, with 7,000 Train, 1,500 Val
  and 1,500 Test images, each with the same number of label files.
- Runtime data source: `datasets/shwd_reviewed_v11` and its target
  `Archive/2026-11-12/Datasets/Official_Source_V11`.
- All `runs` contents, published metrics, checkpoints and epoch histories.
- All existing reports, including
  `docs/reports/PROJECT_HISTORY_MASTER_20261112.md`.
- Application source, environments, verifier, model registry and CLIP weights.
- Remaining root-level dataset junction targets all resolved after deletion.

Active checkpoint SHA-256 values were checked before and after deletion and
remained unchanged:

| Model | File | SHA-256 |
| --- | --- | --- |
| YOLOv8n | `runs/yolov8n_10k_small_20261031/weights/best.pt` | `f32f3ee45308955bb3bf33b9523a451e3df3f8d66939fe31760bb5ace72fb7b2` |
| YOLO11n | `runs/yolo11n_10k_small_20261031/weights/best.pt` | `6297874964221feca7094fe9feacd7fd7b508b771dd6c40bca18f079d56503fd` |

No model, inference threshold or dataset split was changed by this cleanup.

## Post-cleanup application checks

FastAPI TestClient checks completed successfully:

- `GET /api/dataset?pageSize=1`: HTTP 200, `totalDataset=10000`.
- The image URL returned by that dataset response: HTTP 200, 108,717 bytes.
- `GET /api/experiments`: HTTP 200, five published result entries.

These checks cover data browsing and result availability, not browser layout or
fresh model-inference quality.

The full official-dataset integrity audit completed its data checks and saved
`official-dataset-audit.json`: `status=PASS`, `errors=[]`, 10,000 images,
20,000 image/label hashes checked, and no missing or orphan labels. The official
copy matched the retained frozen source, including content and splits.

The audit command subsequently returned exit code 1 because its final console
print could not encode the Vietnamese path using Windows cp1252. This happened
after the report was saved, not during the data checks. The saved JSON was read
back separately to confirm the result; the command itself is not described as
having a successful exit.
