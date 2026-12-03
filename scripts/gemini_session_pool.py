"""Reuse one persistent Claude/Gemini conversation per project work area."""

import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid


ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / '.tmp' / 'gemini-sessions'
POOL = STATE / 'pool.json'
AREAS = ('detection', 'data', 'training', 'camera', 'ui-reports')
LAUNCHER = ROOT / '.agents/skills/claude-gemini-workers/scripts/claude_gemini.py'


def now():
    return datetime.now(timezone.utc).isoformat()


def load_pool():
    if POOL.exists():
        return json.loads(POOL.read_text(encoding='utf-8'))
    return {'version': 1, 'model': 'ag/gemini-3.8-flash-high', 'effort': 'max',
            'slots': {area: {'session_id': None, 'status': 'empty'} for area in AREAS},
            'retired': []}


def save_pool(pool):
    tmp = POOL.with_suffix('.tmp')
    tmp.write_text(json.dumps(pool, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, POOL)


def transcripts(session_id):
    # Session files contain code context, never copied credentials/settings.
    return list((STATE / 'config' / 'projects').glob('*/' + session_id + '.jsonl'))


def context_size(session_id):
    latest = None
    for path in transcripts(session_id):
        for line in path.read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('type') != 'assistant':
                continue
            usage = row.get('message', {}).get('usage', {})
            if usage.get('input_tokens') is not None:
                latest = sum(usage.get(key, 0) or 0 for key in (
                    'input_tokens', 'cache_read_input_tokens', 'cache_creation_input_tokens'))
    return latest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('area', nargs='?', choices=AREAS)
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--prompt-file', type=Path)
    parser.add_argument('--retire', metavar='REASON', help='Retire slot; preserve all history.')
    parser.add_argument('--allow-shell', action='store_true')
    parser.add_argument('--max-turns', type=int, default=12,
                        help='Bound Claude CLI turns for this worker invocation (default: 12).')
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    if args.status:
        print(json.dumps(load_pool(), indent=2))
        return 0
    if not args.area:
        parser.error('Choose a work area or --status.')
    if not args.retire and not args.prompt_file:
        parser.error('--prompt-file is required when running a worker.')
    if args.prompt_file and not args.prompt_file.is_file():
        parser.error('Prompt file does not exist.')
    if args.max_turns is not None and (args.max_turns < 1 or args.max_turns > 64):
        parser.error('--max-turns must be between 1 and 64.')

    # Serialize reservations/updates; separate area locks allow disjoint workers.
    pool_lock = STATE / 'pool.lock'
    area_lock = STATE / (args.area + '.lock')
    try:
        lock_fd = os.open(area_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        parser.error('This area is already reserved. Inspect its job before reusing it.')
    os.write(lock_fd, str(os.getpid()).encode('ascii'))
    os.close(lock_fd)
    try:
        return run_locked(args, parser, pool_lock)
    finally:
        area_lock.unlink(missing_ok=True)


def edit_pool(lock_path, update):
    # Short metadata transactions only; never hold this lock during generation.
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise RuntimeError('Pool metadata is busy. Retry after the other reservation completes.')
    os.close(lock_fd)
    try:
        pool = load_pool()
        result = update(pool)
        save_pool(pool)
        return result
    finally:
        lock_path.unlink(missing_ok=True)


def run_locked(args, parser, pool_lock):
    slot = load_pool()['slots'][args.area]
    if slot.get('status') == 'running':
        parser.error('A worker still owns this slot. Verify completion before clearing it.')
    if args.retire:
        def retire(pool):
            previous = pool['slots'][args.area]
            if previous.get('session_id'):
                pool['retired'].append(dict(previous, area=args.area, retired_at=now(),
                                            reason=args.retire))
            pool['slots'][args.area] = {'session_id': None, 'status': 'empty'}
        edit_pool(pool_lock, retire)
        print('Retired ' + args.area + '; transcripts and logs preserved.')
        return 0

    session_id = slot.get('session_id')
    if session_id:
        if not transcripts(session_id):
            parser.error('Saved transcript is missing. Retire with a reason, then supply a handoff prompt.')
        size = context_size(session_id)
        if slot.get('status') == 'context-full' or (size is not None and size >= 160000):
            parser.error('Context needs a handoff and retirement before starting a replacement.')
    else:
        session_id = str(uuid.uuid4())
    prompt = args.prompt_file.read_text(encoding='utf-8-sig')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + uuid.uuid4().hex[:8]
    out_path = STATE / (args.area + '-' + stamp + '.jsonl')
    err_path = out_path.with_suffix('.stderr.log')

    # Read existing auth into memory first; only transcripts use the writable local directory.
    spec = importlib.util.spec_from_file_location('gemini_launcher', LAUNCHER)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    env = launcher.environment()
    env['CLAUDE_CONFIG_DIR'] = str(STATE / 'config')
    (STATE / 'config').mkdir(exist_ok=True)
    command = [sys.executable, str(LAUNCHER), '--worker']
    if args.allow_shell:
        command.append('--allow-shell')
    command += ['--', '-p', '--resume' if slot.get('session_id') else '--session-id',
                session_id, '--output-format', 'stream-json', '--verbose']
    if args.max_turns is not None:
        command += ['--max-turns', str(args.max_turns)]

    def reserve(pool):
        pool['slots'][args.area] = dict(slot, session_id=session_id, status='running',
            started_at=now(), owner_pid=os.getpid(), log=str(out_path.relative_to(ROOT)),
            prompt_file=str(args.prompt_file), resumed=bool(slot.get('session_id')),
            max_turns=args.max_turns)
    edit_pool(pool_lock, reserve)
    print(json.dumps({'area': args.area, 'session_id': session_id,
                      'resumed': bool(slot.get('session_id')), 'log': str(out_path)}), flush=True)
    code = 2
    error = ''
    try:
        with out_path.open('w', encoding='utf-8') as stdout, err_path.open('w', encoding='utf-8') as stderr:
            process = subprocess.run(command, input=prompt, encoding='utf-8', cwd=ROOT,
                                     env=env, stdout=stdout, stderr=stderr)
            code = process.returncode
    except (OSError, KeyboardInterrupt) as exc:
        error = str(exc)
    finally:
        last_result = {}
        for line in out_path.read_text(encoding='utf-8').splitlines() if out_path.exists() else []:
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if row.get('type') == 'result':
                last_result = row
        errors = str(last_result.get('errors', '')) + str(last_result.get('result', ''))
        too_long = any(text in errors.lower() for text in ('prompt is too long', 'context length exceeded'))
        persisted = bool(transcripts(session_id))
        status = 'context-full' if too_long else (
            'idle' if code == 0 and persisted and not last_result.get('is_error')
            and last_result else 'failed')
        def finish(pool):
            pool['slots'][args.area].update(status=status, finished_at=now(), exit_code=code,
                persisted=persisted, last_input_context_tokens=context_size(session_id),
                result_subtype=last_result.get('subtype'), error=error)
        edit_pool(pool_lock, finish)
        print(json.dumps({'area': args.area, 'status': status, 'persisted': persisted,
                          'exit_code': code}), flush=True)
    return code if status == 'idle' else (code or 2)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
