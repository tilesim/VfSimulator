#!/usr/bin/env python3
"""Summarize one CAModel VF interval or paired NPU graph timings."""
import argparse
import json
import math
import re
import statistics
from pathlib import Path


def camodel(directory, core, start, count):
    def records(suffix, done):
        path = directory / f'{core}.{suffix}.dump'
        with path.open(errors='replace') as stream:
            for line_no, line in enumerate(stream, 1):
                if not re.search(r'\bVF\b', line) or (done and 'vf_execute_time' not in line):
                    continue
                def field(pattern):
                    match = re.search(pattern, line)
                    if match:
                        return match[1]
                    raise ValueError(f'Unknown VF log format at {path}:{line_no}')
                key = (field(r'\bPC:\s*(0x[\da-fA-F]+)').lower(), int(field(r'\bID:\s*(\d+)')))
                cycle = int(field(r'\[(\d+)\]'))
                duration = int(field(r'\bvf_execute_time:\s*(\d+)')) if done else None
                yield key, cycle, duration

    starts = list(records('instr_popped_log', False))
    ends = list(records('instr_log', True))
    if len(starts) != len(ends) or not starts:
        raise ValueError(f'Incomplete log: {len(starts)} starts and {len(ends)} ends')
    if start is None and count is None:
        if len(starts) > 1:
            raise ValueError('Several VFs found. Select a 1-based --first and --count explicitly.')
        start, count = 1, 1
    if start < 1 or count < 1 or start + count - 1 > len(starts):
        raise ValueError('Selected interval outside log')
    index = {}
    for key, end, duration in ends:
        identity = (key, end-duration)
        if identity in index or duration <= 0:
            raise ValueError(f'Ambiguous or invalid VF at {key}')
        index[identity] = end
    calls = []
    for i, (key, begin, _) in enumerate(starts, 1):
        end = index.pop((key, begin), None)
        if end is None or (calls and begin < calls[-1]['start']):
            raise ValueError(f'PC, ID, timing or order mismatch at call {i}: {key}')
        calls.append(dict(call=i, pc=key[0], id=key[1], start=begin, end=end, cycles=end-begin))
    window = calls[start-1:start-1+count]
    return dict(core=core, total_calls=len(calls), calls=window,
                span_cycles=max(c['end'] for c in window)-window[0]['start'],
                sum_cycles=sum(c['cycles'] for c in window))


def graph(path):
    doc = json.loads(path.read_text(encoding='utf-8'))
    pairs = doc['graph']
    if not isinstance(pairs, list) or not pairs:
        raise ValueError('Expected nonempty graph pairs in microseconds')
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2 or not all(
            type(t) in (float, int) and math.isfinite(t) and t > 0 for t in pair
        ):
            raise ValueError(f'Invalid timing pair: {pair!r}')
    original, optimized = map(statistics.median, zip(*pairs))
    changes = [100*(1-b/a) for a,b in pairs]
    quartiles = statistics.quantiles(changes, n=4, method='inclusive') if len(pairs)>1 else None
    return dict(case=doc.get('case'), rounds=len(pairs), wins=sum(x>0 for x in changes),
                original_us=original, optimized_us=optimized, drop_pct=100*(1-optimized/original),
                paired_drop_quartiles_pct=quartiles, output_checks=doc.get('gcheck'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    c = modes.add_parser('camodel')
    c.add_argument('directory', type=Path)
    c.add_argument('--core', default='core0.veccore0')
    c.add_argument('--first', type=int)
    c.add_argument('--count', type=int)
    modes.add_parser('graph').add_argument('path', type=Path)
    args = parser.parse_args()
    try:
        if args.mode == 'camodel':
            if (args.first is None) != (args.count is None):
                parser.error('Use --first and --count together')
            result = camodel(args.directory, args.core, args.first, args.count)
        else:
            result = graph(args.path)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(result, ensure_ascii=False, indent=2))
