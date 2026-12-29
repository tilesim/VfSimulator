#!/usr/bin/env python3
"""Validate one baseline or reproduce a VFSim shortlist on CAModel or an authorized NPU."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess

from camodel import Model, write
from diagnose import summary
from npu import Device
from screen import score, diagnostics, digest


def baseline(a, model):
    trace = a.out/'trace'
    pred, _, note = score(a, a.source, trace)
    stats = summary(trace)
    write(a.out/'diagnosis.json', stats)
    actual = model.measure(a.source, a.out/'base')
    context = actual.get('context', {'metric': 'vf_cycles'})
    measured = actual['measured'] if a.npu_runner else actual['cycles']
    comparable = context['metric'] == 'vf_cycles'
    error = 100*(pred-measured)/measured if comparable else None
    report = dict(source_sha=actual['source_sha'], runner_sha=digest(a.runner),
                  predicted=pred, measured=measured, signed_error_pct=error, context=context,
                  calibration='absolute_cycles' if comparable else 'relative_only',
                  max_error_pct=a.max_error_pct, kernel=a.kernel, diagnostic=note,
                  passed=((error is None or abs(error) <= a.max_error_pct)
                          and diagnostics(trace, note)=='checked'))
    write(a.out/'baseline.json', report)
    print(json.dumps(report, indent=2))
    if not report['passed']:
        raise SystemExit('Review baseline error or model warnings before generating candidates.')


def read(path):
    return json.loads(path.read_text())


def final(a, model):
    gate = read(a.baseline/'baseline.json')
    config = read(a.ranking/'run.json')
    with (a.ranking/'shortlist.csv').open(encoding='utf-8-sig', newline='') as f:
        base, *rows = list(csv.DictReader(f))
    if (not gate['passed'] or model.identity != read(a.baseline/'environment.json')
            or gate['runner_sha'] != config['runner_sha256'] or config['kernel'] != gate['kernel']
            or base['status'] != 'baseline' or gate['source_sha'] != base['sha256']
            or int(base['vfEndCycle']) != gate['predicted']
            or digest(a.baseline/'base/kernel.cce') != gate['source_sha']):
        raise ValueError('Baseline mismatch: verify source, host, data, flags, CANN and runner')
    if not rows or [r['rank'] for r in rows] != [str(i+1) for i in range(len(rows))]:
        raise ValueError('Invalid shortlist')
    results = []
    best, winner = gate['measured'], a.baseline/'base/kernel.cce'
    best_ref = best
    context = gate.get('context', {'metric': 'vf_cycles'})
    for rank, row in enumerate(rows, 1):
        source = Path(row['source'])
        folder = a.out/f'rank-{rank:02}'
        record = dict(rank=rank, path=str(source), predicted=int(row['vfEndCycle']))
        results.append(record)
        try:
            if row['status'] != 'shortlist' or row['diagnostics'] != 'checked':
                raise ValueError('VFSim diagnostics need review')
            if source.suffix != '.cce' or digest(source) != row['sha256']:
                raise ValueError('Changed or invalid CCE input')
            actual = model.measure(source, folder)
            if actual['source_sha'] != row['sha256']:
                raise ValueError('Source changed during measurement')
            if actual.get('context', {'metric': 'vf_cycles'}) != context:
                raise ValueError('Device, workload or measurement scope changed')
            measured = actual['measured'] if a.npu_runner else actual['cycles']
            reference = actual.get('reference', gate['measured'])
            if a.npu_runner:
                record.update(rounds=actual['rounds'], wins=actual['wins'])
            regs = actual.get('observed_registers', {})
            excess = len(regs.get('V', [])) > 32 or len(regs.get('P', [])) > 7
            record.update(status='over_budget' if excess else 'measured', measured=measured,
                          reference=reference, drop_pct=100*(1-measured/reference), observed_registers=regs)
            if not excess and measured/reference < best/best_ref:
                best, best_ref, winner = measured, reference, folder/'kernel.cce'
        except (subprocess.SubprocessError, OSError, ValueError) as exc:
            record.update(status='excluded', reason=str(exc))
        write(a.out/'results.json', results)
        print(rank, record['status'], record.get('measured', record.get('reason')), flush=True)
    complete = all(row['status']=='measured' for row in results)
    report = dict(context=context, reference=best_ref, best=best, source=str(winner),
                  drop_pct=100*(1-best/best_ref), all_measured=complete,
                  requires_review='Check static registers, spills, UB and production-language replay.')
    if context['metric'] == 'vf_cycles':
        report.update(baseline_cycles=best_ref, best_cycles=best)
    shutil.copyfile(winner, a.out/'provisional.cce')
    write(a.out/'summary.json', report)
    print(json.dumps(report, indent=2))
    if not complete:
        raise SystemExit('Shortlist incomplete: inspect results.json and backfill excluded ranks.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest='mode', required=True)
    b = modes.add_parser('baseline')
    b.add_argument('--runner', type=Path, required=True)
    b.add_argument('--source', type=Path, required=True)
    b.add_argument('--max-error-pct', type=float, default=10)
    b.add_argument('--kernel', help='optional VFSim kernel selector')
    b.set_defaults(timeout=120)
    f = modes.add_parser('final')
    f.add_argument('--baseline', type=Path, required=True)
    f.add_argument('--ranking', type=Path, required=True)
    for mode in [b,f]:
        backend = mode.add_mutually_exclusive_group(required=True)
        backend.add_argument('--cann', type=Path, help='CANN toolkit root for CAModel')
        backend.add_argument('--npu-runner', type=Path, help='project benchmark executable for a real NPU')
        for arg in ['case','out']:
            mode.add_argument('--'+arg, type=Path, required=True)
    a = p.parse_args()
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.resolve())
    if a.mode == 'baseline' and (not math.isfinite(a.max_error_pct) or a.max_error_pct < 0
                                 or a.source.suffix != '.cce'):
        p.error('Expected .cce and a finite nonnegative error threshold')
    if a.out.exists():
        p.error('Output must be a new directory')
    a.out.mkdir(parents=True)
    if a.npu_runner:
        reference = a.source if a.mode == 'baseline' else a.baseline/'base/kernel.cce'
        model = Device(a.npu_runner, a.case, a.out, reference)
    else:
        model = Model(a.cann, a.case, a.out)
    if a.mode == 'baseline':
        baseline(a, model)
    else:
        final(a, model)


if __name__ == '__main__':
    main()
