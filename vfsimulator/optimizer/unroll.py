from dataclasses import replace

from vfsimulator.api.common.schema import StorageKind
from vfsimulator.api.tilesim.program import VfSimMemoryAccess
from .dependencies import movable


def factors(loop, nodes):
    if type(loop.count) is not int or loop.unroll != 1 or not nodes or not all(map(movable, nodes)):
        return ()
    return tuple(k for k in range(2, min(8, loop.count) + 1) if loop.count % k == 0)


def _offset(expr, induction, factor, lane):
    constant = expr.constant
    parts = []
    for term in expr.terms:
        c = term.coefficient
        if term.variable_id == induction:
            constant += c * lane
            c *= factor
        parts.append(f"({c} * {term.variable_id})")
    return " + ".join([str(constant), *parts]) if parts else constant


def expand(loop, canonical, vf, values, factor):
    """Materialize ABCABC. Final-copy destinations retain the loop exit names."""
    body, ids, mapping = [], [], {}
    values = dict(values)
    for lane in range(factor):
        for i, (inst, node) in enumerate(zip(loop.body, canonical.body)):
            src = [mapping.get(s, s) for s in inst.src]
            dst = []
            for name in inst.dst:
                new = name
                if lane < factor - 1 and values[name].storage in (
                    StorageKind.REGISTER, StorageKind.PREDICATE_REGISTER
                ):
                    new = f"{name}__vf_{lane}_{i}"
                    while new in values:
                        new += "_"
                    values[new] = replace(values[name], value_id=new)
                mapping[name] = new
                dst.append(new)
            accesses = []
            original_accesses = {a.value_id: a for a in inst.memory_accesses}
            for op in (*node.inputs, *node.outputs):
                a = op.memory_access
                if a:
                    name = vf.values[op.value_id].logical_id
                    original = original_accesses.get(name) or VfSimMemoryAccess(name, a.access_kind.value)
                    accesses.append(replace(original,
                        offset=_offset(a.offset, canonical.induction.variable_id, factor, lane),
                        span=a.span, address_unit_bytes=a.address_unit_bytes,
                    ))
            body.append(replace(inst, src=src, dst=dst, memory_accesses=tuple(accesses)))
            ids.append((i, lane))
    return replace(loop, count=loop.count // factor, body=body,
                   name=canonical.induction.variable_id), values, tuple(ids)
