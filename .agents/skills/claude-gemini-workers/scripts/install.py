"""Install this self-contained skill and discovery pointers without overwriting work."""

import argparse
from pathlib import Path
import sys


SOURCE = Path(__file__).resolve().parents[1]
NAME = 'claude-gemini-workers'
FILES = ('SKILL.md', 'references/worker-prompt.md', 'scripts/claude_gemini.py',
         'scripts/install.py', 'config/claude-gemini.settings.json',
         'config/claude-gemini.mcp.json')
START = '<!-- claude-gemini-workers:start -->'
END = '<!-- claude-gemini-workers:end -->'
BLOCK = '''<!-- claude-gemini-workers:start -->
## Gemini Development Workers

When delegating development work to Gemini through Claude CLI, read
`.agents/skills/claude-gemini-workers/SKILL.md` and use its bundled launcher.
The coordinating AI defines tasks and independently reviews actual artifacts.
Use exact model `ag/gemini-3.8-flash-high` with CLI effort `max`; do not silently
substitute another model. Include applicable project rules in each bare worker
prompt and verify real tool actions, files and tests before accepting completion.
This is development tooling, not AI integration into the business runtime.
<!-- claude-gemini-workers:end -->'''


def plan(project):
    destination = project / '.agents' / 'skills' / NAME
    # Reject directory junctions/symlinks that would write outside the chosen project.
    for folder in (project / '.agents', project / '.agents' / 'skills', destination):
        if not folder.resolve().is_relative_to(project):
            raise ValueError('Skill destination resolves outside the selected project.')
    writes = []
    for relative in FILES:
        source = SOURCE / relative
        target = destination / relative
        if not target.resolve().is_relative_to(project):
            raise ValueError('Bundled file resolves outside the selected project.')
        content = source.read_bytes()
        if target.exists():
            if not target.is_file() or target.read_bytes() != content:
                raise ValueError('Existing skill file differs: ' + str(target))
        else:
            writes.append((target, content))
    for name in ('AGENTS.md', 'CLAUDE.md'):
        target = project / name
        if not target.resolve().is_relative_to(project):
            raise ValueError('Rule file resolves outside the selected project.')
        original = target.read_bytes() if target.exists() else b''
        text = original.decode('utf-8-sig')
        if START in text or END in text:
            if text.count(START) != 1 or text.count(END) != 1:
                raise ValueError('Conflicting rule markers: ' + str(target))
            start, end = text.index(START), text.index(END) + len(END)
            if text[start:end].replace('\r\n', '\n') != BLOCK:
                raise ValueError('Existing worker rule differs: ' + str(target))
        else:
            newline = '\r\n' if b'\r\n' in original else '\n'
            prefix = newline * 2 if original else ''
            writes.append((target, original + (prefix + BLOCK.replace('\n', newline)
                                               + newline).encode('utf-8')))
    return writes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', required=True, type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    project = args.project.resolve()
    if not project.is_dir():
        parser.error('--project must be an existing directory.')
    writes = plan(project)  # Check all conflicts before writing anything.
    for path, content in writes:
        if not args.dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        print(('Would write: ' if args.dry_run else 'Wrote: ') + str(path))
    if not writes:
        print('Already installed; no changes.')
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, ValueError) as error:
        print('Skill installation: ' + str(error), file=sys.stderr)
        sys.exit(2)
