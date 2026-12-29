#!/usr/bin/env python3
"""Sample distinct legal schedules of one explicitly annotated CCE region."""
import argparse
import hashlib
import json
import random
from pathlib import Path


def generate(spec, out, count, seed):
    template, nodes = spec['template'], spec['nodes']
    tasks = {n['id']: set(n['after']) for n in nodes}
    if template.count('@BODY@') != 1 or not nodes or len(tasks) != len(nodes):
        raise ValueError('Expected one @BODY@ and unique node ids')
    done = set()
    for node in nodes:
        if not tasks[node['id']] <= done:
            raise ValueError(f"Missing dependency or invalid baseline order: {node['id']}")
        done.add(node['id'])
    code = {n['id']: n['code'] for n in nodes}
    def render(order):
        return template.replace('@BODY@', '\n'.join('            '+code[n] for n in order)).encode()
    rng = random.Random(seed)
    base = render(tasks)
    seen = {hashlib.sha256(base).digest()}
    out.mkdir(parents=True)
    (out/'variants').mkdir()
    (out/'base.cce').write_bytes(base)
    (out/'search.json').write_text(json.dumps(dict(seed=seed, count=count, spec=spec), indent=2))
    with (out/'orders.jsonl').open('w') as log:
        for attempt in range(max(100, count*10)):
            remaining = dict(tasks)
            order = []
            while remaining:
                choices = [n for n, deps in remaining.items() if deps.isdisjoint(remaining)]
                node = rng.choice(choices)
                del remaining[node]
                order.append(node)
            source = render(order)
            digest = hashlib.sha256(source).digest()
            if digest in seen:
                continue
            name = f'v{len(seen):06}.cce'
            seen.add(digest)
            (out/'variants'/name).write_bytes(source)
            print(json.dumps(dict(name=name, order=order, sha256=digest.hex())), file=log)
            if len(seen)-1 == count:
                break
    return len(seen)-1


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('spec', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--count', type=int, default=1000)
    p.add_argument('--seed', type=int, default=7)
    a = p.parse_args()
    if a.count < 1:
        p.error('count must be positive')
    n = generate(json.loads(a.spec.read_text()), a.out, a.count, a.seed)
    print(f'generated={n} requested={a.count}')
    if n == 0:
        p.error('No distinct schedule found')
