"""Architectural register pressure of a scheduled TileSim program."""
from vfsimulator.api.common.schema import StorageKind
from vfsimulator.api.tilesim import VfSimInst, VfSimLoop


def fits_register_banks(program):
    kinds = (StorageKind.REGISTER, StorageKind.PREDICATE_REGISTER)
    banks = [{n for n, v in program.values.items() if v.storage == k} for k in kinds]
    regs = banks[0] | banks[1]
    # Search budget, not bank capacity: leave one predicate free for allocation.
    limits = (32, 7)
    params = program.params or {}

    def written(nodes):
        result = set()
        for node in nodes:
            if isinstance(node, VfSimLoop):
                result.update(written(node.body))
            elif isinstance(node, VfSimInst):
                result.update(regs.intersection(node.dst))
        return result

    def fits(live, weights):
        return all(sum(weights.get(n, 1) for n in live & bank) <= cap
                   for bank, cap in zip(banks, limits))

    def walk(nodes, live, weights):
        for node in reversed(nodes):
            if isinstance(node, VfSimLoop):
                count = params.get(node.count, node.count)
                factor = params.get(node.unroll, node.unroll)
                local = weights
                if factor != 1:
                    # Implicit AABBCC has no named copies. Conservatively reserve
                    # one slot per lane for loop-written values, not invariants.
                    local = dict(weights)
                    for n in written(node.body):
                        local[n] = local.get(n, 1) * factor
                # One reverse pass for the exit, one for the back-edge:
                # transfer(L) = USE | (L - DEF), hence no third pass is needed.
                for _ in range(1 if count == 1 else 2):
                    previous = live
                    live = walk(node.body, live, local)
                    if live is None:
                        return None
                    if live == previous:
                        break
            elif isinstance(node, VfSimInst):
                dst = regs.intersection(node.dst)
                # Even a dead destination needs space at writeback. A source
                # dying here may share a slot with the new destination.
                if not fits(live | dst, weights):
                    return None
                live = (live - dst) | regs.intersection(node.src)
                if not fits(live, weights):
                    return None
        return live

    return walk(program.body, set(), {}) is not None
