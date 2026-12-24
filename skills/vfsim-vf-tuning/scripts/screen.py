#!/usr/bin/env python3
"""Score one fixed, equal-work VF workload with the VFSim C++ runner."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(a, path, trace=None):
    cmd = [str(a.runner), '--cce' if path.suffix == '.cce' else '--trace', str(path)]
    if a.kernel:
        cmd.extend(['--cce-kernel', a.kernel])
    if trace:
        cmd.extend(['--out-dir', str(trace)])
    result = subprocess.run(cmd, env=dict(os.environ, VFSIM_SCORING_STREAM='0' if trace else '1'),
                            capture_output=True, text=True, timeout=a.timeout)
    fields = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    if result.returncode:
        raise ValueError((result.stderr or result.stdout or 'runner failed').strip()[-1000:])
    cycles = int(fields['vfEndCycle'])
    count = int(fields['linearInstCount'])
    if cycles <= 0 or count <= 0:
        raise ValueError('Empty VF or invalid cycle count')
    if trace and not (trace / 'start_by_cycle.json').is_file():
        raise ValueError('Missing trace. Check runner and output directory.')
    return cycles, count, result.stderr.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('runner', 'baseline', 'candidates', 'out'):
        p.add_argument('--'+key, type=Path, required=True)
    p.add_argument('--kernel', help='common VF name for all CCE files')
    p.add_argument('--top', type=int, default=10)
    p.add_argument('--timeout', type=int, default=120, help='seconds per run')
    p.add_argument('--full', action='store_true', help='export all traces and check every warning file')
    a = p.parse_args()
    for key in ('runner', 'baseline', 'candidates', 'out'):
        setattr(a, key, getattr(a, key).resolve())
    ext = a.baseline.suffix
    if not a.baseline.is_file() or ext not in ('.cce', '.json') or (a.kernel and ext != '.cce'):
        p.error('Need a .cce or canonical .json baseline. --kernel requires .cce.')
    if not a.runner.is_file() or min(a.top, a.timeout) < 1:
        p.error('Check runner path, top and timeout.')
    paths = sorted(f.resolve() for f in a.candidates.glob('*'+ext)
                   if f.is_file() and f.resolve() != a.baseline)
    if not paths or a.out.exists():
        p.error('Provide candidates with the baseline extension and a new output path.')
    if not a.full:
        help_text = subprocess.check_output([str(a.runner), '--help'], text=True, timeout=15)
        if 'VFSIM_SCORING_STREAM' not in help_text:
            p.error('Runner does not advertise streamed scoring. Use --full.')
    a.out.mkdir(parents=True)
    (a.out/'run.json').write_text(json.dumps(dict(vars(a), runner_sha256=digest(a.runner)),
                                            default=str, indent=2), encoding='utf-8')
    rows, seen = [], {}
    for i, path in enumerate([a.baseline, *paths]):
        trace = a.out/f'trace-{i:05d}'
        row = dict(source=str(path), sha256=digest(path), status='pending', vfEndCycle='',
                   linearInstCount='', predicted_drop_pct='', rank='', diagnostics='unchecked',
                   trace='', note='')
        rows.append(row)
        if row['sha256'] in seen:
            row.update(status='duplicate', note=seen[row['sha256']])
            continue
        seen[row['sha256']] = str(path)
        try:
            export = a.full or i == 0
            cycles, count, note = score(a, path, trace if export else None)
            if i == 0 and not a.full and score(a, path)[:2] != (cycles, count):
                raise ValueError('Baseline scores differ between stream and trace. Retry with --full.')
            row.update(status='scored', vfEndCycle=cycles, linearInstCount=count, note=note)
            if export:
                row.update(trace=trace.name, diagnostics=diagnostics(trace, note))
        except (ValueError, KeyError, OSError, subprocess.TimeoutExpired) as error:
            row.update(status='failed', note=str(error))
            if i == 0:
                save(a.out/'scores.csv', rows)
                sys.exit(f'Baseline failed: {error}')
    base = rows[0]['vfEndCycle']
    rows[0].update(status='baseline', predicted_drop_pct=0)
    selected = []
    for row in sorted((r for r in rows if r['status']=='scored'), key=lambda r:r['vfEndCycle']):
        row['predicted_drop_pct'] = round(100*(1-row['vfEndCycle']/base), 3)
        if len(selected) >= a.top:
            continue
        if not a.full:
            path = Path(row['source'])
            trace = a.out/f"pick-{len(selected)+1:03d}-{row['sha256'][:12]}"
            try:
                cycles, count, note = score(a, path, trace)
                if (cycles, count) != (row['vfEndCycle'], row['linearInstCount']) or digest(path)!=row['sha256']:
                    raise ValueError('Stream/trace or source mismatch. Recheck and retry with --full.')
                row.update(trace=trace.name, diagnostics=diagnostics(trace, note), note=note)
            except (ValueError, KeyError, OSError, subprocess.TimeoutExpired) as error:
                row.update(status='failed', note=str(error))
                continue
        selected.append(row)
        row.update(rank=len(selected), status='review' if 'review' in
                   (row['diagnostics'], rows[0]['diagnostics']) else 'shortlist')
    save(a.out/'scores.csv', rows)
    save(a.out/'shortlist.csv', [rows[0], *selected])
    print(f"baseline={base}, shortlist={len(selected)}, failed={sum(r['status']=='failed' for r in rows)}")
    if not selected:
        sys.exit('No valid candidates. See scores.csv.')


def diagnostics(trace, note):
    return 'review' if note or (trace/'model_warnings.json').exists() else 'checked'


def save(target, rows):
    with target.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
