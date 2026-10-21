<!-- claude-gemini-workers:start -->
## Gemini Development Workers

When delegating development work to Gemini through Claude CLI, read
`.agents/skills/claude-gemini-workers/SKILL.md` and use its bundled launcher.
The coordinating AI defines tasks and independently reviews actual artifacts.
Use exact model `ag/gemini-3.8-flash-high` with CLI effort `max`; do not silently
substitute another model. Include applicable project rules in each bare worker
prompt and verify real tool actions, files and tests before accepting completion.
This is development tooling, not AI integration into the business runtime.
<!-- claude-gemini-workers:end -->
