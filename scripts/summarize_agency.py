"""Extract actual Claude CLI final answers; never invent completion for active jobs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in sorted((ROOT / "docs").glob("agency-*.jsonl")):
    raw = path.read_bytes()
    content = raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8", errors="replace")
    rows = []
    for line in content.splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    completed = next((row for row in reversed(rows) if row.get("type") == "result"), None)
    if completed:
        report = completed.get("result", "")
        path.with_name(path.stem + "-report.md").write_text(str(report), encoding="utf-8")
        print(path.stem, completed.get("subtype"), "report extracted")
    else:
        print(path.stem, "no final result yet")
