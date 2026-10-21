param([Parameter(Mandatory=$true)][ValidateSet('software-architect','backend-architect','frontend-developer','devops-automator','reality-checker')][string]$Role)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$roleBody = Get-Content ".agents/skills/agency-agents/references/$Role.md" -Raw -Encoding UTF8
$contractBody = Get-Content 'docs/agency-task-contract.md' -Raw -Encoding UTF8
$roleTask = @{
  'software-architect' = 'Audit backend/app.py and docs/claude-camera-brief.md. Identify API/lifecycle contradictions and the smallest concrete fixes. Read-only, no edits. Return at most 8 findings with file/line evidence, no broad redesign.'
  'backend-architect' = 'Audit backend/app.py and scripts/register_model.py. Focus real request.form after streaming body, model manifests/label validation, concurrent readiness and predictions, invalid uploads. Read-only, no edits. Return at most 8 concrete findings with source evidence.'
  'frontend-developer' = 'Read frontend/src/screens/CameraScreen.tsx and camera.css, docs/claude-camera-brief.md and .agents/skills/frontend-design/SKILL.md. Fix concrete camera lifecycle, stale results, readiness and responsive problems. ONLY edit CameraScreen.tsx and camera.css. No shell or other file edits. Stop tracks on late getUserMedia, abort inference/unmount, one in-flight request, match frozen frame to boxes. Return exact changes and remaining risks.'
  'devops-automator' = 'Audit setup.ps1, start.ps1, scripts/train.py, scripts/evaluate.py, scripts/prepare_dataset.py. Read-only no edits. Check runnable Windows commands, explicit failures, reproducible train/val/test, metrics compatibility frontend/src/utils/validation.ts. Return at most 8 concrete findings with source evidence.'
  'reality-checker' = 'Read session.md, frontend/src/screens/CameraScreen.tsx, backend/app.py and docs/agency-task-contract.md. Read-only no edits. Audit whether user can start webcam, whether absent weights handled honestly, and if actual SHWD inference/training was verified. No invented screenshot/test claims. Return remaining blockers and evidence needed, at most 8 findings.'
}[$Role]
$promptBody = "$roleBody`n`n# Actual leader contract (takes precedence over role examples)`n$contractBody`n`n# Your assignment`n$roleTask"
$toolList = if ($Role -eq 'frontend-developer') { 'Read,Write,Edit' } else { 'Read' }
$promptBody | claude -p --bare --model ag/gemini-3.8-flash-high --effort high --permission-mode acceptEdits --tools $toolList --allowedTools $toolList --no-session-persistence --output-format stream-json --verbose > "docs/agency-$Role.jsonl"
if ($LASTEXITCODE -ne 0) { throw "Agency task failed: $Role" }
