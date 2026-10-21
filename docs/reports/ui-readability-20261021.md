# Readability review - 2026-10-21

Scope: local Training/Experiments and Comparison screens, desktop 1280px and mobile 390px. Existing amber theme retained. Checks use the bundled Checklist Design Table/Tabs references and UI/UX Pro Max.

## Observed before changes

- Epoch table renders 100 rows and 11 columns simultaneously. Values and delta badges occupy the same cell line.
- Published results table shows five rows spanning Train, Val, Test and two model families together.
- Comparison page presents separate JSON and quality-report selectors with repeated tables.
- Delta badges already include signed values and semantic red/green colors; percentage-point semantics remain in tooltips.
- Desktop document fits viewport; table density and source context remain the main readability issues.

## Acceptance checks

| Check | Expected | Verification |
| --- | --- | --- |
| Epoch history views | Quality/Loss/Timing separated, all epochs reachable | Browser: six quality columns, four loss columns; timing has epoch duration, accumulated time and LR |
| Pagination | 20 rows/page, deltas use prior consecutive epoch in full history | Browser: default 100-81, next page 80-61; source uses exact epoch-minus-one lookup |
| Published result scope | Explicit model/variant/split, compatible reference only | Browser: one selected family/variant/run/split; YOLO11 does not show YOLOv8 analysis; missing variant S stays empty; stale reference resets |
| Comparison source | Measured report and JSON comparison separated | Browser: independent source buttons, JSON-only CSV export in JSON source; full assessment report downloads explicitly cover all runs |
| Comparison mode | One table for two-model or before/after at a time | Browser: exclusive modes; before/after requires two distinct runs of same family and split |
| Categories | Aggregate, per-class, operation/test and all metrics accessible | Browser: 5 aggregate, 11 per-class, 5 operation/test; All exposes exactly 21 metric rows |
| Layout | Internal table scrolling, no document overflow, focus visible | Browser: 1280px viewport/document 1265px; 390px viewport/document 375px. Visible focus on run selector; history scroller 538px client height with 1177px content |
| Actual data | Original CSV/published metrics/report hashes unchanged | SHA-256 comparison: all three original files unchanged |

No dataset, training, checkpoint or acceptance threshold changes are part of this UI task.

## Independent verification

- Claude CLI worker completed naturally using configured model `ag/gemini-3.8-flash-high`, CLI effort `max`; actual Read/Edit actions and completion recorded locally in `worker-proof.json`. Coordinator reviewed and corrected the resulting files.
- `npm run build`: passed. Vite initially hit sandbox EPERM on temporary configuration; the final approved build passed.
- `npm run test:metrics`: passed. No backend code changed, so Python training/evaluation tests were not rerun for this UI-only change.
- Actual YOLOv8 baseline to hard-example test comparison: Precision +1.14% green; Recall -0.74%, AP50 -0.48%, AP50-95 -1.69% red. Tooltips retain percentage-point semantics.
- Fresh page reload: zero browser console errors captured after reload. Final desktop/mobile screenshots are local evidence under `docs/model-quality/readable-ui-20261021/` (ignored, not published).
- Existing CSV epoch 100 metrics and frozen checkpoint evaluation remain distinct. Unknown historical per-class data remains unavailable.

## Checklist Design audit

| Table checklist item | Result | Evidence / relevance |
| --- | --- | --- |
| Table header | Present | Labeled columns; sticky headers and epoch column; visible model/run/split context |
| Row style | Present | Dividers, stripe/hover treatment, solid sticky backgrounds |
| Spacing | Present | Values and deltas stacked; shared cell padding; compact views |
| Search | Partial | No free-text search; model/run/split/category filters and 20-row pages cover current 21-metric and 100-epoch views |
| Actions | Present | Metric details, source artifacts, scoped export and report downloads |
| Filter and sort | Present | Family/variant/run/split, metric category and epoch sort direction |
| Responsiveness | Present | Internal table scroll; verified 390px and 1280px document widths |
| Pagination | Present | Latest 20 epochs by default; older epochs remain reachable |

| Tabs checklist item | Result | Evidence |
| --- | --- | --- |
| Labels | Present | Quality/Loss/Time; evaluation/JSON source; comparison modes |
| Content area | Present | Only active source and comparison table rendered |
| Style | Present | Active amber border/background and inactive neutral controls |
| Item order | Present | Evaluation source, Test split and aggregate metrics open first |
| States | Present | Active `aria-pressed`, hover, focus and disabled pagination states; semantic button groups, no incomplete ARIA tab implementation |

This audit does not establish new model accuracy or acceptance results. Existing evaluation failures and missing physical-camera FPS measurements are unchanged.
