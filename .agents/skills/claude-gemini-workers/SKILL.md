---
name: claude-gemini-workers
description: Delegate bounded coding, UI, documentation and verification tasks to Gemini 3.8 Flash High through Claude CLI and an existing compatible router. Use when Gemini workers or this CLI integration are requested; includes a portable launcher and project installer.
---

# Gemini Workers Through Claude CLI

This skill is development tooling. Do not add an LLM to the project's business runtime.
The coordinating AI owns architecture, assignments and independent acceptance.
Workers execute scoped tasks through Claude CLI; they are not native Codex subagents.

## Start

Resolve `<skill-dir>` to this SKILL.md's directory. Run from the target project root
so file operations belong to that project, even when the skill is installed elsewhere:

```sh
python "<skill-dir>/scripts/claude_gemini.py" --check
python "<skill-dir>/scripts/claude_gemini.py" --worker -- -p --output-format stream-json --verbose < task-prompt.txt
```

PowerShell stdin equivalent:

```powershell
Get-Content -Raw task-prompt.txt | python "<skill-dir>/scripts/claude_gemini.py" --worker -- -p --output-format stream-json --verbose
```

Prerequisites: Python 3.9+, Claude CLI on PATH, a running router exposing the
Anthropic messages protocol and `/models`, and the exact registered model
`ag/gemini-3.8-flash-high`. Existing credentials come from `~/.claude/settings.json`
(or `CLAUDE_CONFIG_DIR/settings.json`) and explicit process environment overrides.
Provide `ANTHROPIC_BASE_URL` including the API prefix, plus `ANTHROPIC_AUTH_TOKEN`
or `ANTHROPIC_API_KEY`. Do not copy credentials into project files or prompts.
An OpenAI-only endpoint is insufficient for Claude CLI.

## Assign And Accept

Read the target project's rules and current worktree first. Use the assignment
template in [references/worker-prompt.md](references/worker-prompt.md). Include
applicable project instructions explicitly: worker `--bare` mode does not
automatically load CLAUDE.md, project hooks or MCP configuration.

- Give each worker exact owned files, behavior/invariants, relevant context,
  acceptance commands, expected artifacts and the actions outside its scope.
- Delegate substantial independent tasks when useful; choose concurrency to fit
  resources and assign disjoint file sets. Do not force a worker count or quota.
- Require actual Edit/Read tool actions. In the verified CLI, Edit creates files;
  asking for an unavailable Write tool previously caused empty responses.
- Add `--allow-shell` only if the assignment needs test/build commands. It enables
  Bash and may still require ordinary CLI permission approval. Never bypass permissions.
- Inspect stream tool events, errors, permission denials, real files and diffs;
  rerun relevant checks independently. Acknowledgments, zero exit status, model
  promises and an empty final response do not prove implementation.
- If no work occurs, inspect exposed tools and exact errors, then retry once with
  a smaller concrete assignment. After another failure, report the blocker or
  handle the authorized task directly; do not loop on acknowledgments.

Keep secrets, customer records and private infrastructure details out of worker
prompts. Deployment, destructive commands, credential/provider changes and
external publication require their own applicable authorization.
Report implemented, locally verified and deployed states separately.

## Verified Profile And Troubleshooting

The supplied profile pins the exact router ID and CLI `--effort max`, registers
`modelOverrides` and sets consistent model defaults. This was tested on Claude
Code 2.1.301 and 9Router 0.5.95. Re-run a small Edit -> Read canary after upgrades.
Upstream tier is `high`; independent upstream `max` reasoning is not established.
CLI context is conservatively 200K, even if a router advertises 1M. Compatibility
accounting may name Claude Opus 4.6; it does not establish provider model or cost.

If discovery fails, check the existing endpoint/auth and exact registered ID;
do not silently change to Claude, another model or another provider. If the model
diagnostic returns, inspect the profile's modelOverrides and CLI version. Do not
hide stderr. If tools are absent, check Read/Edit exposure before changing prompts.

## Install Into Another Project

Copy this entire skill folder, or run its installer against an existing directory:

```sh
python "<skill-dir>/scripts/install.py" --project "/path/to/other-project"
```

The installer copies only bundled files to `.agents/skills/claude-gemini-workers`
and adds marked pointers to AGENTS.md and CLAUDE.md, preserving existing text.
It refuses changed destination files or conflicting rule markers. Identical
reinstallation is safe. Inspect conflicts manually; no force overwrite is provided.
It does not install credentials, Claude CLI or a router. Other AI applications can
read this SKILL.md explicitly; automatic discovery depends on their own support.
