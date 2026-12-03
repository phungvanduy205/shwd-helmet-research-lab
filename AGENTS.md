<!-- claude-gemini-workers:start -->
## Gemini Development Workers

When delegating development work to Gemini through Claude CLI, read
`.agents/skills/claude-gemini-workers/SKILL.md` and use its bundled launcher.
The coordinating AI defines tasks and independently reviews actual artifacts.
Use exact model `ag/gemini-3.8-flash-high` with CLI effort `max`; do not silently
substitute another model. Include applicable project rules in each bare worker
prompt and verify real tool actions, files and tests before accepting completion.
This is development tooling, not AI integration into the business runtime.

Reuse the relevant saved Gemini conversation through
`scripts/gemini_session_pool.py` before starting another session. Keep about five
work areas: detection, data, training, camera, and ui-reports. These are reusable
contexts, not five mandatory concurrent workers. Supply current file ownership,
verified results and remaining work on each continuation. Replace a session only
when its context is too large or its saved transcript cannot be recovered; save
a concise handoff and retain its logs. Retire long sessions from the active pool
without deleting important history. Add another area only for a distinct need.
<!-- claude-gemini-workers:end -->

## Quality First

The user's first priority is measured detection quality and real-world accuracy.
Defer UI redesign, cosmetic reports and speed optimization until those checks
meet the agreed acceptance criteria. Measurement tools and evidence reports that
support quality work are in scope.

- Compare YOLOv8n and YOLO11n on the same frozen dataset, protocol and explicit
  confidence. The current target is at least 93% Precision and Recall for each
  class; aggregate mAP alone is insufficient.
- Report missed heads, false hardhats and background false positives separately,
  including distant/small heads and non-construction hats or head coverings.
- Recheck known failure images after each inference/model change. Keep these
  development images outside Train/Val/Test, then test new crowded scenes after
  the known regressions pass. Never call a repeatedly tuned cohort independent.
- Evaluate actual HTTP/web outputs, not just raw detector boxes or box counts.
  Partial annotations support only their reviewed regions, not global accuracy.
- Preserve user-controlled confidence and full-frame image/camera coverage.
- Do not activate a candidate in backend/models/active.json until matched Val
  and real-case evidence justify it. Save both improvements and regressions with
  checkpoint/dataset identity. Missing evidence remains unknown, never passed.
- No claim of flawless real-world operation follows from finite tests. Report
  the tested conditions and remaining failures plainly.
