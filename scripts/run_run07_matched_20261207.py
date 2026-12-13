"""Reproduce RUN-07 task/budget settings using our unrestricted MUSA pipeline."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

HOME = Path('/root/autodl-tmp/dyj-musa')
FRAMEWORK = HOME / 'KernelWeaver-MUSA'
BENCHMARK = HOME / 'KernelBench-MUSA'
STUDENT = Path('/root/autodl-tmp/kw-kbm-15k5-run07-20261206')
AUDIT = HOME / 'results/reference_full_20261129_210642/manifest.json'
ENV_FILE = Path('/root/agent_full_eval/env/pk_env.local')
CPU_PYTHON = '/root/miniconda3/envs/musa-phase25-cpu/bin/python'
JUDGE_PYTHON = '/root/miniconda3/envs/musa-phase25-musa/bin/python'
PINS = {
    'benchmark': '24266bdbe69a928ef9304e38e07e12c0215da014f7ebb61fb9a3de771de86f8f',
    'audit': '6048031d9d2619fd9fa02de338f623f245b2fbd4361fec17e55303ce63ed135b',
    'scripts/evaluate_musa_candidate.py': 'b9921d0c01b0ee10d1b08dc6303eabf45d6f6092e7ef706fc58af50291caf927',
    'src/kernelbench/candidate_eval.py': '0892f453d521d5be15c8612782b2d0c4ae29ef36941fa5ecd0eac8e9fb4d104e',
}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def task_runs(root, level, pid, student=False):
    name = f'L{level}P{pid}'
    if student:
        return [root / 'out' / name / 'run.json', root / 'out/retry1' / name / 'run.json']
    return [root / phase / name / 'run/run.json' for phase in ('first', 'retry1')]


def nodes(path):
    if not path.is_file():
        return [], {}
    data = json.loads(path.read_text())
    values = data.get('nodes', {})
    if isinstance(values, dict):
        values = values.values()
    return [n for n in values if n.get('node_id') != 'root' and n.get('origin') != 'root'], data


def summarize(paths):
    values, provider_errors, attempts = [], 0, 0
    completed = 0
    for path in paths:
        ns, data = nodes(path)
        completed += bool(data)
        values.extend(ns)
        provider_errors += data.get('stats', {}).get('provider_errors', 0)
        attempts += data.get('stats', {}).get('attempt_count', 0)
    correct = [n for n in values if n.get('compile_ok') and n.get('correct')]
    speeds = [n['speedup'] for n in correct if isinstance(n.get('speedup'), (int, float)) and math.isfinite(n['speedup']) and n['speedup'] > 0]
    return {'completed_searches': completed, 'attempts': attempts,
            'candidates': len(values), 'compiled_candidates': sum(bool(n.get('compile_ok')) for n in values),
            'correct_candidates': len(correct), 'compile_ok': any(n.get('compile_ok') for n in values),
            'correct': bool(correct), 'best_correct_speedup': max(speeds) if speeds else None,
            'provider_errors': provider_errors,
            'failures': dict(Counter(n.get('failure_type') or n.get('latest_failure_stage') or 'unclassified'
                                     for n in values if not n.get('correct')))}


def metrics(rows):
    count = len(rows)
    speeds = [r['best_correct_speedup'] for r in rows if r['best_correct_speedup'] is not None]
    return {'accepted_tasks': count, 'completed_tasks': sum(r['completed_searches'] > 0 for r in rows),
            'compiled_tasks': sum(r['compile_ok'] for r in rows), 'solved_tasks': sum(r['correct'] for r in rows),
            'compile_rate': sum(r['compile_ok'] for r in rows) / count if count else None,
            'correct_rate': sum(r['correct'] for r in rows) / count if count else None,
            'fast_tasks': sum(s > 1 for s in speeds),
            'fast_rate': sum(s > 1 for s in speeds) / count if count else None,
            'geomean_speedup_solved': math.exp(statistics.mean(map(math.log, speeds))) if speeds else None,
            'median_speedup_solved': statistics.median(speeds) if speeds else None,
            'mean_speedup_solved': statistics.mean(speeds) if speeds else None,
            'best_speedup': max(speeds) if speeds else None,
            'candidates': sum(r['candidates'] for r in rows),
            'compiled_candidates': sum(r['compiled_candidates'] for r in rows),
            'correct_candidates': sum(r['correct_candidates'] for r in rows),
            'provider_errors': sum(r['provider_errors'] for r in rows)}


def report(base, tasks):
    result = {'updated_at_utc': now(), 'note': 'Root scaffolds excluded. First=up to5 framework iterations; cumulative=first plus one fresh search on unsuccessful tasks. Missing speedups excluded from speed statistics.'}
    for label, root, student in [('ours', base, False), ('student', STUDENT, True)]:
        all_rows = []
        for level, pid in tasks:
            paths = task_runs(root, level, pid, student)
            all_rows.append({'level': level, 'problem_id': pid,
                             'first': summarize(paths[:1]), 'cumulative': summarize(paths)})
        result[label] = {'tasks': all_rows}
        for phase in ('first', 'cumulative'):
            result[label][phase] = metrics([r[phase] for r in all_rows])
            result[label][phase + '_by_level'] = {str(level): metrics([r[phase] for r in all_rows if r['level'] == level]) for level in (1, 2, 3)}
    write_json(base / 'comparison.json', result)
    lines = ['# Matched RUN-07 comparison', '', result['note'], '',
             '| Code / budget | Completed tasks | Compile | Correct | Fast >1 | Geomean solved | Provider errors |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for label in ('ours', 'student'):
        for phase in ('first', 'cumulative'):
            m = result[label][phase]
            gm = m['geomean_speedup_solved']
            lines.append(f"| {label} / {phase} | {m['completed_tasks']}/15 | {m['compiled_tasks']}/15 | {m['solved_tasks']}/15 | {m['fast_tasks']}/15 | {gm:.4f} | {m['provider_errors']} |" if gm is not None else
                         f"| {label} / {phase} | {m['completed_tasks']}/15 | {m['compiled_tasks']}/15 | {m['solved_tasks']}/15 | {m['fast_tasks']}/15 | pending | {m['provider_errors']} |")
    (base / 'comparison.md').write_text('\n'.join(lines) + '\n')


def argv_for(base, phase, level, pid):
    folder = base / phase / f'L{level}P{pid}'
    return ['run-kb-musa', '--kb-root', str(BENCHMARK), '--reference-audit-manifest', str(AUDIT),
            '--expected-kb-source-sha256', PINS['benchmark'], '--expected-audit-sha256', PINS['audit'],
            '--expected-runner-sha256', PINS['scripts/evaluate_musa_candidate.py'],
            '--expected-candidate-eval-sha256', PINS['src/kernelbench/candidate_eval.py'],
            '--level', str(level), '--problem-id', str(pid), '--output-dir', str(folder / 'run'),
            '--cache-root', str(HOME / 'cache' / base.name / phase / f'L{level}P{pid}'),
            '--judge-python', JUDGE_PYTHON, '--judge-settings-profile', 'official_default',
            '--experiment', 'musa_main', '--search-config', 'main_memory_on', '--route-config', 'all_api',
            '--workflow', 'stark', '--provider', 'openai-compatible', '--max-attempts', '5',
            '--candidate-edit-mode', 'full_source', '--env-file', str(ENV_FILE), '--verbose']


def worker(base, phase, level, pid):
    sys.path.insert(0, str(base / 'framework_snapshot'))
    from src.cli import main
    from src.providers.openai_provider import OpenAICompatibleProvider
    folder = base / phase / f'L{level}P{pid}'
    original = OpenAICompatibleProvider._post_json
    requests = 0

    def capture(self, endpoint, body):
        nonlocal requests
        requests += 1
        index = requests
        write_json(folder / f'request-{index:03d}.json', {'endpoint': endpoint, 'body': body})
        try:
            response = original(self, endpoint, body)
        except Exception as exc:
            write_json(folder / f'response-{index:03d}-error.json',
                       {'type': type(exc).__name__, 'message': str(exc).replace(self.config.api_key, '[REDACTED]')[:6000]})
            raise
        write_json(folder / f'response-{index:03d}.json', response)
        return response

    OpenAICompatibleProvider._post_json = capture
    os.environ['PYRAMID_COST_LOG'] = str(folder / 'cost_http.jsonl')
    os.environ['PYRAMID_COST_TASK'] = f'{phase}:L{level}/P{pid}'
    return main(argv_for(base, phase, level, pid))


def campaign(base):
    base.mkdir(parents=True, exist_ok=True)
    if any(p.name != 'launcher.log' for p in base.iterdir()):
        raise RuntimeError('Output must be fresh; refusing to overwrite an experiment')
    state = {'status': 'preflight', 'pid': os.getpid(), 'started_at_utc': now(), 'runs': []}
    write_json(base / 'supervisor.json', state)
    try:
        # A private immutable runtime copy prevents later source edits changing this run.
        snapshot = base / 'framework_snapshot'
        snapshot.mkdir()
        for name in ('src', 'configs', 'knowledge', 'scripts'):
            shutil.copytree(FRAMEWORK / name, snapshot / name,
                            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        for name in ('pyproject.toml', 'setup.py', 'stark_cli.py'):
            shutil.copy2(FRAMEWORK / name, snapshot / name)
        manifest = {str(p.relative_to(snapshot)): sha(p) for p in sorted(snapshot.rglob('*')) if p.is_file()}
        write_json(base / 'framework_manifest.json', manifest)
        shutil.copy2(STUDENT / 'sample.json', base / 'student_sample.json')
        sample = json.loads((base / 'student_sample.json').read_text())
        tasks = sorted((r['level'], r['problem_id']) for r in sample['samples'])
        assert len(tasks) == 15 and len(set(tasks)) == 15
        sys.path.insert(0, str(snapshot))
        from src.cli import _build_parser, _build_provider
        from src.evaluation.kb_musa_revision import benchmark_source_sha256
        from src.evaluation.kb_musa_source import load_kb_musa_source_inventory
        from src.evaluation.kb_musa_candidate import build_kb_musa_candidate_task
        assert benchmark_source_sha256(BENCHMARK) == PINS['benchmark'], 'Benchmark changed'
        assert sha(AUDIT) == PINS['audit'], 'Audit changed'
        for name in ('scripts/evaluate_musa_candidate.py', 'src/kernelbench/candidate_eval.py'):
            assert sha(BENCHMARK / name) == PINS[name], name
        inventory = load_kb_musa_source_inventory(BENCHMARK, AUDIT, expected_kb_commit='sha256:' + PINS['benchmark'], expected_audit_sha256=PINS['audit'])
        for level, pid in tasks:
            build_kb_musa_candidate_task(inventory, level, pid)
            expected = next(r['source_sha256'] for r in sample['samples'] if (r['level'], r['problem_id']) == (level, pid))
            paths = list((BENCHMARK / 'KernelBench' / f'level{level}').glob(f'{pid}_*.py'))
            assert len(paths) == 1 and sha(paths[0]) == expected, f'Task source changed: {level}/{pid}'
        args = _build_parser().parse_args(argv_for(base, 'first', *tasks[0]))
        provider = _build_provider(args, 'musa_main')
        from dataclasses import asdict
        generation = asdict(provider.config)
        generation.pop('api_key')
        assert generation['model'] == 'gpt-6-astra'
        assert generation['paired_cache_mode'] == 'off'
        probe_provider = provider.with_overrides(timeout_seconds=90, max_retries=1)
        probe = probe_provider._post_json(provider.config.base_url + '/chat/completions',
                                         {'model': provider.config.model, 'messages': [{'role': 'user', 'content': 'Reply OK.'}], 'max_tokens': 64})
        assert probe.get('choices'), 'API probe returned no choices'
        write_json(base / 'api_probe.json', {'ok': True, 'model': probe.get('model'), 'usage': probe.get('usage')})
        git_head = subprocess.check_output(['git', '-C', str(FRAMEWORK), 'rev-parse', 'HEAD'], text=True).strip()
        git_status = subprocess.check_output(['git', '-C', str(FRAMEWORK), 'status', '--porcelain'], text=True)
        write_json(base / 'experiment.json', {'started_at_utc': now(), 'tasks': tasks, 'generation': generation,
                   'framework_head': git_head, 'framework_status': git_status, 'pins': PINS,
                   'framework_manifest_sha256': sha(base / 'framework_manifest.json'),
                   'candidate_edit_mode': 'full_source', 'budget': '5 iterations per search; retry unsuccessful tasks once',
                   'search_profile': 'main_memory_on', 'experiment': 'musa_main', 'workflow': 'stark',
                   'judge': sample['frozen_config']['judge_settings'], 'student_sample_sha256': sha(base / 'student_sample.json')})
        env = os.environ.copy()
        env['PYTHONUNBUFFERED'] = '1'
        for phase in ('first', 'retry1'):
            todo = tasks if phase == 'first' else [t for t in tasks if not summarize(task_runs(base, *t)[:1])['correct']]
            for level, pid in todo:
                gpu = subprocess.run(['mthreads-gmi'], capture_output=True, text=True, timeout=15)
                if gpu.returncode or 'No running processes found' not in gpu.stdout:
                    state.update(status='device_busy_stopped', current_task=[level, pid], phase=phase)
                    write_json(base / 'supervisor.json', state)
                    return
                folder = base / phase / f'L{level}P{pid}'
                folder.mkdir(parents=True)
                (folder / 'device_before.txt').write_text(gpu.stdout)
                write_json(folder / 'invocation.json', {'python': CPU_PYTHON, 'argv': argv_for(base, phase, level, pid)})
                state.update(status='running', current_task=[level, pid], phase=phase)
                write_json(base / 'supervisor.json', state)
                start = time.monotonic()
                with (folder / 'console.log').open('w') as output:
                    process = subprocess.Popen([CPU_PYTHON, str(Path(__file__).resolve()), '--output', str(base),
                                                '--worker', '--phase', phase, '--level', str(level), '--problem-id', str(pid)],
                                               cwd=snapshot, env=env, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT)
                    state['worker_pid'] = process.pid
                    write_json(base / 'supervisor.json', state)
                    rc = process.wait()
                summary = summarize([folder / 'run/run.json'])
                record = {'phase': phase, 'task': [level, pid], 'returncode': rc, 'seconds': round(time.monotonic() - start, 3), **summary}
                state['runs'].append(record)
                write_json(base / 'supervisor.json', state)
                report(base, tasks)
                if not summary['completed_searches']:
                    raise RuntimeError(f'Incomplete search {phase} L{level}P{pid}; inspect console.log')
                # Do not spend the whole campaign on a dead API route.
                recent = state['runs'][-2:]
                if len(recent) == 2 and all(r['provider_errors'] >= 5 and r['candidates'] == 0 for r in recent):
                    raise RuntimeError('Two searches produced only provider errors; campaign stopped')
        state.update(status='completed', finished_at_utc=now())
        state.pop('worker_pid', None)
        write_json(base / 'supervisor.json', state)
        report(base, tasks)
    except Exception as exc:
        state.update(status='failed', error_type=type(exc).__name__, error=str(exc), finished_at_utc=now())
        write_json(base / 'supervisor.json', state)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--phase', choices=('first', 'retry1'))
    parser.add_argument('--level', type=int)
    parser.add_argument('--problem-id', type=int)
    args = parser.parse_args()
    if args.worker:
        sys.exit(worker(args.output.resolve(), args.phase, args.level, args.problem_id))
    campaign(args.output.resolve())
