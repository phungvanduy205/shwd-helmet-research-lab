"""Launch Claude Code with the verified Gemini profile and existing router auth."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.error
import urllib.request


ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'config' / 'claude-gemini.settings.json'
MODEL = 'ag/gemini-3.8-flash-high'


def environment():
    current = os.environ.copy()
    env = current.copy()
    config_dir = (Path(current['CLAUDE_CONFIG_DIR']) if current.get('CLAUDE_CONFIG_DIR')
                  else Path.home() / '.claude')
    settings = config_dir / 'settings.json'
    if settings.is_file():
        saved = json.loads(settings.read_text(encoding='utf-8-sig'))
        # Reuse credentials in memory; never copy them into the project profile.
        env.update({k: str(v) for k, v in saved.get('env', {}).items()})
    if current.get('ANTHROPIC_AUTH_TOKEN') or current.get('ANTHROPIC_API_KEY'):
        env.pop('ANTHROPIC_AUTH_TOKEN', None)
        env.pop('ANTHROPIC_API_KEY', None)
    env.update(current)
    profile = json.loads(PROFILE.read_text(encoding='utf-8'))
    env.update(profile['env'])
    return env


def check_router(env):
    base = env.get('ANTHROPIC_BASE_URL', '').rstrip('/')
    key = env.get('ANTHROPIC_AUTH_TOKEN') or env.get('ANTHROPIC_API_KEY')
    if not base or not key:
        raise RuntimeError('Existing ANTHROPIC_BASE_URL and router credential are required.')
    request = urllib.request.Request(base + '/models', headers={'Authorization': 'Bearer ' + key})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            models = json.load(response).get('data', [])
    except urllib.error.HTTPError as error:
        raise RuntimeError('Router model discovery failed: HTTP ' + str(error.code)) from None
    except urllib.error.URLError:
        raise RuntimeError('Router model discovery failed: endpoint unavailable.') from None
    found = next((m for m in models if m.get('id') == MODEL), None)
    if found is None:
        raise RuntimeError('Required Gemini model is absent from router /models.')
    return {'model': MODEL, 'listed': True, 'tools': found.get('capabilities', {}).get('tools'),
            'router_context_tokens': found.get('context_length'), 'cli_context_tokens': 200000,
            'cli_effort': 'max'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--worker', action='store_true', help='Isolated Read/Edit employee session.')
    parser.add_argument('--allow-shell', action='store_true', help='Also enable Bash for a worker.')
    parser.add_argument('--check', action='store_true', help='Check router model registration without generation.')
    parser.add_argument('cli_args', nargs=argparse.REMAINDER, help='Claude CLI arguments after --.')
    args = parser.parse_args()
    forwarded = args.cli_args[1:] if args.cli_args[:1] == ['--'] else args.cli_args
    blocked = ('--model', '--settings', '--effort', '--fallback-model', '--tools', '--allowedTools',
               '--allowed-tools', '--permission-mode', '--dangerously-skip-permissions',
               '--mcp-config', '--strict-mcp-config', '--setting-sources')
    if any(value.split('=', 1)[0] in blocked for value in forwarded):
        parser.error('Model, effort, tool and permission flags belong to this launcher profile.')
    if args.allow_shell and not args.worker:
        parser.error('--allow-shell requires --worker.')
    env = environment()
    if args.check:
        print(json.dumps(check_router(env), indent=2))
        return 0
    check_router(env)
    executable = shutil.which('claude.exe') or shutil.which('claude')
    if not executable:
        raise RuntimeError('Claude CLI is not on PATH.')
    command = [executable, '--settings', str(PROFILE), '--model', MODEL, '--effort', 'max']
    if args.worker:
        # This CLI exposes Edit (including file creation), not the old Write tool.
        tools = 'Read,Edit,Bash' if args.allow_shell else 'Read,Edit'
        command += ['--bare', '--tools', tools, '--allowedTools', tools,
                    '--permission-mode', 'acceptEdits', '--strict-mcp-config',
                    '--mcp-config', str(ROOT / 'config' / 'claude-gemini.mcp.json')]
    return subprocess.call(command + forwarded, env=env)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (RuntimeError, OSError, ValueError) as error:
        print('Gemini launcher: ' + str(error), file=sys.stderr)
        sys.exit(2)
