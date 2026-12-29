#!/usr/bin/env python3
"""Summarize VFSim issue and blocked cycles without adding overlapping stalls."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def summary(trace):
    def records(name):
        with (trace/(name+'.json')).open() as lines:
            for line in lines:
                if line.strip():
                    yield json.loads(line)
    ops = Counter()
    busy = defaultdict(set)
    blocked = defaultdict(set)
    for r in records('start_by_cycle'):
        ops[r['op']] += 1
        port = r.get('exu_port')
        unit = f'EXU{port}' if port is not None else r['op_class']
        busy[unit].add(r['cy'])
    all_cycles = set().union(*busy.values())
    span = max(all_cycles)-min(all_cycles)+1
    for name in ['idu_resource_blocked', 'idu_address_blocked']:
        for r in records(name):
            blocked[r.get('blocked_reason') or name].add(r['cy'])
    return dict(dynamic_count=sum(ops.values()), ops=ops, issue_span=span,
                no_start_cycles=span-len(all_cycles),
                active_cycles={k: len(v) for k,v in busy.items()},
                blocked_cycles={k: len(v) for k,v in blocked.items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('trace', type=Path)
    print(json.dumps(summary(p.parse_args().trace), indent=2))
