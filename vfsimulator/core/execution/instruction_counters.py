"""Trip-weighted selection counters over a post-LICM Canonical graph."""
from dataclasses import dataclass
from vfsimulator.api.common.schema import CanonicalInstruction, CanonicalLoop


@dataclass
class InstructionCounters:
    predicate_sets: int = 0
    vector_dups: int = 0
    loop_vector_dups: int = 0
    horizontal_reductions: int = 0
    loop_loads: int = 0


def count_instruction_counters(vf_info, context):
    counters = InstructionCounters()

    def add(field, multiplier):
        value = getattr(counters, field) + multiplier
        if value > 2**63 - 1:
            raise OverflowError('instruction counter exceeds int64')
        setattr(counters, field, value)

    def visit(nodes, multiplier, depth):
        for node in nodes:
            if isinstance(node, CanonicalLoop):
                count = node.count
                if isinstance(count, str):
                    count = vf_info.params[count] if count in vf_info.params else int(count)
                if count < 0 or multiplier * count > 2**63 - 1:
                    raise ValueError('instruction counter loop count is invalid or overflows int64')
                if count:
                    visit(node.body, multiplier * count, depth + (not node.block_repeat))
            elif isinstance(node, CanonicalInstruction):
                op = node.opcode
                if op in ('VCADD', 'VCMIN', 'VCMAX'):
                    add('horizontal_reductions', multiplier)
                if depth and op in ('VLDS', 'PLDS'):
                    add('loop_loads', multiplier)
                if op in ('PSET_B8', 'PSET_B16', 'PSET_B32'):
                    add('predicate_sets', multiplier)
                if op in ('VDUP', 'VDUPS'):
                    add('vector_dups', multiplier)
                    if depth:
                        add('loop_vector_dups', multiplier)

    visit(context, 1, 0)
    return counters
